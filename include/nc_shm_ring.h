#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NC_SHM_RING_MAGIC        0x4E434952u /* "NCIR" */
#define NC_SHM_RING_VERSION      1u
#define NC_SHM_RING_SLOTS        3
#define NC_SHM_RING_HEADER_BYTES 4096u
#define NC_SHM_RING_SLOT_BYTES   28463104u /* 4096-aligned >= 3*1540*1540*4 (28,459,200 B) */

typedef enum nc_shm_slot_state {
    NC_SHM_FREE      = 0,
    NC_SHM_WRITING   = 1,
    NC_SHM_READY     = 2,
    NC_SHM_CONSUMING = 3
} nc_shm_slot_state_t;

typedef struct nc_shm_ring nc_shm_ring_t;

/* Deterministically derive POSIX SHM object name (e.g. "/nc_imgring_<hex>") from Unix socket path */
void nc_shm_ring_name_from_sock(const char* sock_path, char* out_name, size_t out_cap);

/* Create/reset POSIX SHM image ring (called once by nemochonk_engine daemon) */
nc_shm_ring_t* nc_shm_ring_create(const char* shm_name);

/* Open existing POSIX SHM image ring (called by HTTP worker processes) */
nc_shm_ring_t* nc_shm_ring_open(const char* shm_name);

/* Unmap & close handle (does NOT unlink SHM object) */
void nc_shm_ring_close(nc_shm_ring_t* ring);

/* Close handle AND shm_unlink (called by daemon on clean shutdown) */
void nc_shm_ring_destroy(nc_shm_ring_t* ring);

/*
 * Atomically reserve `count` (1..3) FREE slots for writing (deadlock-free all-or-nothing!).
 * Repairs EOWNERDEAD mutexes and reclaims WRITING slots owned by dead PIDs.
 * Returns 0 on success (filling out_slots[0..count-1] and out_gens[0..count-1]), -1 if busy/error.
 */
int nc_shm_ring_reserve(
    nc_shm_ring_t* ring,
    int count,
    int* out_slots,
    uint64_t* out_gens);

/* Copy `byte_len` bytes into reserved WRITING slot `slot_idx` (checked against gen & owner PID). */
int nc_shm_ring_write(
    nc_shm_ring_t* ring,
    int slot_idx,
    uint64_t gen,
    uint32_t height,
    uint32_t width,
    const void* data,
    uint32_t byte_len);

/* Transition `count` WRITING slots atomically to READY (returns 0 on success). */
int nc_shm_ring_commit(
    nc_shm_ring_t* ring,
    int count,
    const int* slots,
    const uint64_t* gens);

/* Abort/release `count` WRITING or READY slots owned by this process back to FREE. */
void nc_shm_ring_abort(
    nc_shm_ring_t* ring,
    int count,
    const int* slots,
    const uint64_t* gens);

/*
 * Daemon consumer: verify (slot_idx, gen, height, width, expected_bytes), transition READY -> CONSUMING,
 * copy FP32 CHW payload into `dst_buf`, and immediately transition CONSUMING -> FREE.
 * Returns 0 on success, -1 on mismatch/invalid state.
 */
int nc_shm_ring_consume_copy(
    nc_shm_ring_t* ring,
    int slot_idx,
    uint64_t gen,
    uint32_t expected_height,
    uint32_t expected_width,
    void* dst_buf,
    uint32_t expected_bytes);

#ifdef __cplusplus
}
#endif
