# syntax=docker/dockerfile:1
# NemoChonk Nano container. Build from repo root:
#   docker build -f docker/Dockerfile --build-arg TARGET=spark -t nemochonk-nano:spark .
# See docker/README.md.
# nvidia/cuda 13.3.1 devel/runtime ubuntu24.04: published for linux/amd64 + linux/arm64.
ARG CUDA_VERSION=13.3.1
# apt versions follow the pinned CUDA base tag
# hadolint global ignore=DL3008

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
# both | spark (sm_121a, DGX Spark GB10) | pro6000 (sm_120a, RTX PRO 6000)
ARG TARGET=both
ARG MAKE_JOBS=8
RUN apt-get update \
 && apt-get install -y --no-install-recommends make g++ gcc \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile ./
COPY include ./include
COPY src ./src
# Only the serving binaries; the test suite is not built.
RUN make -j"${MAKE_JOBS}" TARGET="${TARGET}" build/nemochonk_engine build/libnc_shm.so

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:${PATH} \
    PY_BIN=/opt/venv/bin/python \
    ROOT=/opt/nemochonk \
    DEFAULT_MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Preview \
    HF_HOME=/models/.hf \
    RUN_DIR=/tmp/nemochonk-run \
    NC_NO_LOCAL=1
# runtime image already ships libcublas/libcublasLt; libcuda comes from the host driver.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# Same Python deps as scripts/setup_wsl.sh: numpy + pillow (tokenizer, PCA sidecar),
# mistral-common (tokenizer), huggingface_hub (hf CLI for scripts/download_model.sh).
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install numpy pillow huggingface_hub \
 && { /opt/venv/bin/pip install --pre "mistral-common>=2.0.0rc1" \
      || /opt/venv/bin/pip install mistral-common; }
WORKDIR /opt/nemochonk
COPY --from=build /src/build/nemochonk_engine /src/build/libnc_shm.so ./build/
COPY server ./server
COPY scripts/config.sh scripts/download_model.sh scripts/build_pca_head.py ./scripts/
COPY docker/entrypoint.sh /usr/local/bin/nemochonk-entrypoint
EXPOSE 8888
ENTRYPOINT ["/usr/local/bin/nemochonk-entrypoint"]
CMD ["serve"]
