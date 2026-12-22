# Docker

Containerised NemoChonk Nano: `nemochonk_engine` + `server/http_server.py` in one container.
Uses the same env vars as `scripts/config.sh`. Weights stay on the host.

Needs: NVIDIA driver with CUDA 13 support, Docker with the NVIDIA Container Toolkit, Compose v2.24+.

## Build

| host | command |
|---|---|
| DGX Spark (GB10, arm64, sm_121a) | `TARGET=spark docker compose build` |
| RTX PRO 6000 (x86_64, sm_120a) | `TARGET=pro6000 docker compose build` |
| both archs in one fatbin | `docker compose build` |

Base image: `nvidia/cuda:13.0.2-{devel,runtime}-ubuntu24.04` (amd64 + arm64). Override with `--build-arg CUDA_TAG=...`.

## Weights

Host dir `${MODELS_DIR:-~/models/hf}` is mounted at `/models`. The model lives in
`/models/NemoChonk-Nano-95B-A7B-Preview` (~59 GiB, plus the PCA sidecar built on first start).

```bash
TARGET=spark docker compose run --rm nemochonk download   # or AUTO_DOWNLOAD=1 on first up
```

Already have the weights elsewhere: `MODELS_DIR=/path/to/parent docker compose up -d`, or set
`MODEL_DIR=/models/<subdir>`.

## Run

```bash
TARGET=spark docker compose up -d
docker compose logs -f          # cold start quantizes weights (~17 min)
curl http://localhost:8888/health
```

Stop with `docker compose down`: the entrypoint stops both processes and removes the socket and `/dev/shm` ring.
If either process dies, the container exits non-zero and `restart: unless-stopped` brings it back.

## Config

Set in the shell or in `.env` next to `docker-compose.yml`: `PORT`, `GDP_QUANT`, `TRUNK_QUANT`,
`LM_HEAD_QUANT`, `MAX_SEQ_LEN`, `MAX_SLOTS`, `HTTP_WORKERS`, `MTP_STEPS`, `SKIP_PCA`, `API_KEY`,
`HF_TOKEN`, `ENGINE_TIMEOUT`. Any `NC_*` tuning var from `scripts/start.sh` also works via `.env`.

Without compose:

```bash
docker build --build-arg TARGET=spark -t nemochonk-nano:spark .
docker run --gpus all --shm-size=256m -p 8888:8888 -v ~/models/hf:/models nemochonk-nano:spark
```
