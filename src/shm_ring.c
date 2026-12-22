#define _GNU_SOURCE
#include "nc_shm_ring.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct nc_shm_slot_meta {
    uint32_t state;
    uint32_t height;
    uint32_t width;
    uint32_t byte_len;
    uint32_t owner_pid;
    uint32_t pad0;
    uint64_t generation;
} nc_shm_slot_meta_t;

typedef struct nc_shm_header {
    uint32_t magic;
    uint32_t version;
    uint32_t num_slots;
    uint32_t slot_stride_bytes;
    uint64_t next_gen;
    pthread_mutex_t mu;
    nc_shm_slot_meta_t slots[NC_SHM_RING_SLOTS];
} nc_shm_header_t;

struct nc_shm_ring {
    char name[128];
    int fd;
    size_t total_bytes;
    uint8_t* base;
    nc_shm_header_t* hdr;
};

static size_t ring_total_bytes(void) {
    return (size_t)NC_SHM_RING_HEADER_BYTES +
           (size_t)NC_SHM_RING_SLOTS * (size_t)NC_SHM_RING_SLOT_BYTES;
}

void nc_shm_ring_name_from_sock(const char* sock_path, char* out_name, size_t out_cap) {
    uint64_t h = 14695981039346656037ULL;
    if (sock_path) {
        for (const unsigned char* p = (const unsigned char*)sock_path; *p; ++p) {
            h ^= (uint64_t)(*p);
            h *= 1099511628211ULL;
        }
    }
    snprintf(out_name, out_cap, "/nc_imgring_%08x", (unsigned int)(h & 0xFFFFFFFFu));
}

static int lock_robust(pthread_mutex_t* mu) {
    int rc = pthread_mutex_lock(mu);
    if (rc == EOWNERDEAD) {
        pthread_mutex_consistent(mu);
        return 0;
    }
    return (rc == 0) ? 0 : -1;
}

static int pid_is_dead(uint32_t pid) {
    if (pid == 0) return 1;
    if (kill((pid_t)pid, 0) == -1 && errno == ESRCH) {
        return 1;
    }
    return 0;
}

static void reclaim_abandoned_writers_locked(nc_shm_header_t* hdr) {
    for (int i = 0; i < NC_SHM_RING_SLOTS; ++i) {
        nc_shm_slot_meta_t* m = &hdr->slots[i];
        /* Reclaim abandoned WRITING or READY slots whose writer process died (NEVER touch CONSUMING!) */
        if ((m->state == NC_SHM_WRITING || m->state == NC_SHM_READY) && pid_is_dead(m->owner_pid)) {
            m->state     = NC_SHM_FREE;
            m->height    = 0;
            m->width     = 0;
            m->byte_len  = 0;
            m->owner_pid = 0;
            m->generation++;
        }
    }
}

nc_shm_ring_t* nc_shm_ring_create(const char* shm_name) {
    if (!shm_name || shm_name[0] != '/') return NULL;
    shm_unlink(shm_name);

    int fd = shm_open(shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) return NULL;

    size_t sz = ring_total_bytes();
    if (ftruncate(fd, (off_t)sz) != 0) {
        close(fd);
        shm_unlink(shm_name);
        return NULL;
    }

    void* ptr = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        shm_unlink(shm_name);
        return NULL;
    }

    nc_shm_header_t* hdr = (nc_shm_header_t*)ptr;
    memset(hdr, 0, NC_SHM_RING_HEADER_BYTES);
    hdr->magic             = NC_SHM_RING_MAGIC;
    hdr->version           = NC_SHM_RING_VERSION;
    hdr->num_slots         = NC_SHM_RING_SLOTS;
    hdr->slot_stride_bytes = NC_SHM_RING_SLOT_BYTES;
    hdr->next_gen          = 1;

    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
    pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
    int rc = pthread_mutex_init(&hdr->mu, &attr);
    pthread_mutexattr_destroy(&attr);
    if (rc != 0) {
        munmap(ptr, sz);
        close(fd);
        shm_unlink(shm_name);
        return NULL;
    }

    nc_shm_ring_t* ring = (nc_shm_ring_t*)calloc(1, sizeof(nc_shm_ring_t));
    if (!ring) {
        munmap(ptr, sz);
        close(fd);
        shm_unlink(shm_name);
        return NULL;
    }
    snprintf(ring->name, sizeof(ring->name), "%s", shm_name);
    ring->fd          = fd;
    ring->total_bytes = sz;
    ring->base        = (uint8_t*)ptr;
    ring->hdr         = hdr;
    return ring;
}

nc_shm_ring_t* nc_shm_ring_open(const char* shm_name) {
    if (!shm_name || shm_name[0] != '/') return NULL;
    int fd = shm_open(shm_name, O_RDWR, 0600);
    if (fd < 0) return NULL;

    size_t sz = ring_total_bytes();
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sz) {
        close(fd);
        return NULL;
    }

    void* ptr = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return NULL;
    }

    nc_shm_header_t* hdr = (nc_shm_header_t*)ptr;
    if (hdr->magic != NC_SHM_RING_MAGIC || hdr->version != NC_SHM_RING_VERSION ||
        hdr->num_slots != NC_SHM_RING_SLOTS || hdr->slot_stride_bytes != NC_SHM_RING_SLOT_BYTES) {
        munmap(ptr, sz);
        close(fd);
        return NULL;
    }

    nc_shm_ring_t* ring = (nc_shm_ring_t*)calloc(1, sizeof(nc_shm_ring_t));
    if (!ring) {
        munmap(ptr, sz);
        close(fd);
        return NULL;
    }
    snprintf(ring->name, sizeof(ring->name), "%s", shm_name);
    ring->fd          = fd;
    ring->total_bytes = sz;
    ring->base        = (uint8_t*)ptr;
    ring->hdr         = hdr;
    return ring;
}

void nc_shm_ring_close(nc_shm_ring_t* ring) {
    if (!ring) return;
    if (ring->base) munmap(ring->base, ring->total_bytes);
    if (ring->fd >= 0) close(ring->fd);
    free(ring);
}

void nc_shm_ring_destroy(nc_shm_ring_t* ring) {
    if (!ring) return;
    char name_copy[128];
    snprintf(name_copy, sizeof(name_copy), "%s", ring->name);
    nc_shm_ring_close(ring);
    if (name_copy[0] == '/') shm_unlink(name_copy);
}

int nc_shm_ring_reserve(
    nc_shm_ring_t* ring,
    int count,
    int* out_slots,
    uint64_t* out_gens)
{
    if (!ring || !ring->hdr || count <= 0 || count > NC_SHM_RING_SLOTS || !out_slots || !out_gens) {
        return -1;
    }
    nc_shm_header_t* hdr = ring->hdr;
    if (lock_robust(&hdr->mu) != 0) return -1;

    reclaim_abandoned_writers_locked(hdr);

    int found[NC_SHM_RING_SLOTS];
    int nf = 0;
    for (int i = 0; i < NC_SHM_RING_SLOTS && nf < count; ++i) {
        if (hdr->slots[i].state == NC_SHM_FREE) {
            found[nf++] = i;
        }
    }
    if (nf < count) {
        pthread_mutex_unlock(&hdr->mu);
        return -1;
    }

    uint32_t my_pid = (uint32_t)getpid();
    for (int k = 0; k < count; ++k) {
        int s = found[k];
        uint64_t g = hdr->next_gen++;
        if (g == 0) g = hdr->next_gen++;
        hdr->slots[s].state      = NC_SHM_WRITING;
        hdr->slots[s].height     = 0;
        hdr->slots[s].width      = 0;
        hdr->slots[s].byte_len   = 0;
        hdr->slots[s].owner_pid  = my_pid;
        hdr->slots[s].generation = g;
        out_slots[k]             = s;
        out_gens[k]              = g;
    }

    pthread_mutex_unlock(&hdr->mu);
    return 0;
}

int nc_shm_ring_write(
    nc_shm_ring_t* ring,
    int slot_idx,
    uint64_t gen,
    uint32_t height,
    uint32_t width,
    const void* data,
    uint32_t byte_len)
{
    if (!ring || !ring->hdr || !data || slot_idx < 0 || slot_idx >= NC_SHM_RING_SLOTS) return -1;
    if (byte_len == 0 || byte_len > NC_SHM_RING_SLOT_BYTES) return -1;
    uint64_t expected = (uint64_t)3u * (uint64_t)height * (uint64_t)width * 4ULL;
    if (expected != (uint64_t)byte_len) return -1;

    nc_shm_header_t* hdr = ring->hdr;
    uint32_t my_pid = (uint32_t)getpid();
    if (lock_robust(&hdr->mu) != 0) return -1;
    nc_shm_slot_meta_t* m = &hdr->slots[slot_idx];
    if (m->state != NC_SHM_WRITING || m->generation != gen || m->owner_pid != my_pid) {
        pthread_mutex_unlock(&hdr->mu);
        return -1;
    }
    m->height   = height;
    m->width    = width;
    m->byte_len = byte_len;
    pthread_mutex_unlock(&hdr->mu);

    uint8_t* dst = ring->base + (size_t)NC_SHM_RING_HEADER_BYTES +
                   (size_t)slot_idx * (size_t)NC_SHM_RING_SLOT_BYTES;
    memcpy(dst, data, byte_len);
    return 0;
}

int nc_shm_ring_commit(
    nc_shm_ring_t* ring,
    int count,
    const int* slots,
    const uint64_t* gens)
{
    if (!ring || !ring->hdr || count <= 0 || count > NC_SHM_RING_SLOTS || !slots || !gens) return -1;
    nc_shm_header_t* hdr = ring->hdr;
    uint32_t my_pid = (uint32_t)getpid();
    if (lock_robust(&hdr->mu) != 0) return -1;

    for (int k = 0; k < count; ++k) {
        int s = slots[k];
        if (s < 0 || s >= NC_SHM_RING_SLOTS) {
            pthread_mutex_unlock(&hdr->mu);
            return -1;
        }
        nc_shm_slot_meta_t* m = &hdr->slots[s];
        if (m->state != NC_SHM_WRITING || m->generation != gens[k] || m->owner_pid != my_pid || m->byte_len == 0) {
            pthread_mutex_unlock(&hdr->mu);
            return -1;
        }
    }
    for (int k = 0; k < count; ++k) {
        hdr->slots[slots[k]].state = NC_SHM_READY;
    }
    pthread_mutex_unlock(&hdr->mu);
    return 0;
}

void nc_shm_ring_abort(
    nc_shm_ring_t* ring,
    int count,
    const int* slots,
    const uint64_t* gens)
{
    if (!ring || !ring->hdr || count <= 0 || count > NC_SHM_RING_SLOTS || !slots || !gens) return;
    nc_shm_header_t* hdr = ring->hdr;
    uint32_t my_pid = (uint32_t)getpid();
    if (lock_robust(&hdr->mu) != 0) return;

    for (int k = 0; k < count; ++k) {
        int s = slots[k];
        if (s < 0 || s >= NC_SHM_RING_SLOTS) continue;
        nc_shm_slot_meta_t* m = &hdr->slots[s];
        if ((m->state == NC_SHM_WRITING || m->state == NC_SHM_READY) &&
            m->generation == gens[k] && m->owner_pid == my_pid) {
            m->state     = NC_SHM_FREE;
            m->height    = 0;
            m->width     = 0;
            m->byte_len  = 0;
            m->owner_pid = 0;
            m->generation++;
        }
    }
    pthread_mutex_unlock(&hdr->mu);
}

int nc_shm_ring_consume_copy(
    nc_shm_ring_t* ring,
    int slot_idx,
    uint64_t gen,
    uint32_t expected_height,
    uint32_t expected_width,
    void* dst_buf,
    uint32_t expected_bytes)
{
    if (!ring || !ring->hdr || !dst_buf || slot_idx < 0 || slot_idx >= NC_SHM_RING_SLOTS) return -1;
    if (expected_bytes == 0 || expected_bytes > NC_SHM_RING_SLOT_BYTES) return -1;

    nc_shm_header_t* hdr = ring->hdr;
    if (lock_robust(&hdr->mu) != 0) return -1;

    nc_shm_slot_meta_t* m = &hdr->slots[slot_idx];
    if (m->state != NC_SHM_READY || m->generation != gen ||
        m->height != expected_height || m->width != expected_width ||
        m->byte_len != expected_bytes) {
        pthread_mutex_unlock(&hdr->mu);
        return -1;
    }
    m->state = NC_SHM_CONSUMING;
    pthread_mutex_unlock(&hdr->mu);

    const uint8_t* src = ring->base + (size_t)NC_SHM_RING_HEADER_BYTES +
                         (size_t)slot_idx * (size_t)NC_SHM_RING_SLOT_BYTES;
    memcpy(dst_buf, src, expected_bytes);

    if (lock_robust(&hdr->mu) == 0) {
        if (m->state == NC_SHM_CONSUMING && m->generation == gen) {
            m->state     = NC_SHM_FREE;
            m->height    = 0;
            m->width     = 0;
            m->byte_len  = 0;
            m->owner_pid = 0;
            m->generation++;
        }
        pthread_mutex_unlock(&hdr->mu);
    }
    return 0;
}
