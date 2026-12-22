#!/usr/bin/env python3
"""Build the ~17 MiB PCA-64 Fast MTP Draft LM Head sidecar (`nc_pca64.bin`).

Why this exists:
  NemoChonk-Nano's LM head is [262144, 3072] BF16 = 1.61 GB.
  Running 3-step MTP reads that full LM head 3 times per cycle = 4.83 GB!
  Projecting through a rank-64 FP8 PCA shortlist reduces draft LM-head traffic
  by ~70x (4.83 GB -> 0.07 GB) while target verification remains 100% exact.

Uses streaming randomized SVD over `output.weight` from the safetensors shards
in < 2 GiB RAM (pure NumPy, no PyTorch required).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import numpy as np


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = arr.astype(np.float32, copy=False).view(np.uint32)
    # Round-to-nearest-even
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def f32_to_fp8_e4m3_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [V, R] float32 matrix per-row to FP8 E4M3 (stored as uint8) + float32 scale."""
    amax = np.max(np.abs(mat), axis=1, keepdims=True)
    scales = np.maximum(amax / 448.0, 1e-12).astype(np.float32)
    scaled = np.clip(mat / scales, -448.0, 448.0).astype(np.float32)

    # Software IEEE/OCP FP8 E4M3FN encoder (1 sign, 4 exp bias=7, 3 mantissa)
    u32 = scaled.view(np.uint32)
    sign = ((u32 >> 31) & 1).astype(np.uint8) << 7
    exp = ((u32 >> 23) & 0xFF).astype(np.int32) - 127 + 7
    mant = (u32 & 0x7FFFFF).astype(np.uint32)

    out = np.zeros(scaled.shape, dtype=np.uint8)
    # Normal range: 1 <= exp <= 15
    norm_mask = (exp >= 1) & (exp <= 15)
    m_round = (mant[norm_mask] + (1 << 19)) >> 20
    e_norm = exp[norm_mask] + (m_round >> 3)
    m_norm = m_round & 7
    # Clamp max finite E4M3FN = 0x7E (exp=15, mant=6 -> 448.0)
    overflow = (e_norm > 15) | ((e_norm == 15) & (m_norm > 6))
    e_norm = np.where(overflow, 15, e_norm)
    m_norm = np.where(overflow, 6, m_norm)
    out[norm_mask] = sign[norm_mask] | (e_norm.astype(np.uint8) << 3) | m_norm.astype(np.uint8)

    # Subnormal range: -2 <= exp <= 0
    sub_mask = (exp <= 0) & (exp >= -2)
    shift = (1 - exp[sub_mask]).astype(np.uint32)
    full_m = (1 << 23) | mant[sub_mask]
    m_sub = (full_m + (1 << (19 + shift))) >> (20 + shift)
    m_sub = np.minimum(m_sub, 7)
    out[sub_mask] = sign[sub_mask] | m_sub.astype(np.uint8)

    return out, scales.squeeze(1)


def find_output_weight(model_dir: str) -> tuple[str, int, int, int, int]:
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            if "output.weight" in hdr:
                info = hdr["output.weight"]
                v, d = int(info["shape"][0]), int(info["shape"][1])
                off0, off1 = info["data_offsets"]
                return path, 8 + hlen + off0, off1 - off0, v, d
    raise FileNotFoundError(f"output.weight not found in {model_dir}/*.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--chunk-rows", type=int, default=32768)
    args = ap.parse_args()

    shard_path, data_off, _, vocab, dim = find_output_weight(args.model_dir)
    print(f"[pca] Found output.weight [{vocab}, {dim}] in {os.path.basename(shard_path)}")

    r = args.rank
    k = r + args.oversample
    rng = np.random.default_rng(12345)
    omega = rng.standard_normal((dim, k), dtype=np.float32)

    # Streaming randomized range finder (2 power iterations over W^T W for sharp singular vectors!)
    # Computes B = W^T (W Omega) in chunks without ever holding W in RAM as float32!
    def matmul_wtw(mat_dk: np.ndarray) -> np.ndarray:
        accum = np.zeros_like(mat_dk, dtype=np.float64)
        with open(shard_path, "rb") as f:
            for r0 in range(0, vocab, args.chunk_rows):
                nr = min(args.chunk_rows, vocab - r0)
                f.seek(data_off + r0 * dim * 2)
                w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
                y = w_chunk @ mat_dk  # [nr, k]
                accum += w_chunk.T @ y  # [dim, k]
        q, _ = np.linalg.qr(accum.astype(np.float32))
        return q

    print(f"[pca] Running streaming randomized SVD (rank={r}, chunk={args.chunk_rows})...")
    Q = matmul_wtw(omega)
    Q = matmul_wtw(Q)  # 2nd power iteration -> near-exact top-r right singular subspace!

    # Compute small [k, k] Gram matrix G = Q^T (W^T W) Q to order exact top-r right singular vectors V_r
    gram = np.zeros((k, k), dtype=np.float64)
    with open(shard_path, "rb") as f:
        for r0 in range(0, vocab, args.chunk_rows):
            nr = min(args.chunk_rows, vocab - r0)
            f.seek(data_off + r0 * dim * 2)
            w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
            wq = w_chunk @ Q  # [nr, k]
            gram += wq.T @ wq

    eigvals, eigvecs = np.linalg.eigh(gram)
    top_idx = np.argsort(eigvals)[::-1][:r]
    V_r = (Q @ eigvecs[:, top_idx]).T.astype(np.float32)  # [r, dim]
    V_r_bf16 = f32_to_bf16_u16(V_r)

    # Project full output.weight onto V_r^T -> U_r = W @ V_r^T ([vocab, r]) and quantize to FP8 E4M3!
    U_fp8 = np.empty((vocab, r), dtype=np.uint8)
    U_scale = np.empty((vocab,), dtype=np.float32)
    Vt = V_r.T.copy()

    with open(shard_path, "rb") as f:
        for r0 in range(0, vocab, args.chunk_rows):
            nr = min(args.chunk_rows, vocab - r0)
            f.seek(data_off + r0 * dim * 2)
            w_chunk = bf16_bytes_to_f32(f.read(nr * dim * 2), (nr, dim))
            u_chunk = w_chunk @ Vt  # [nr, r]
            q_chunk, s_chunk = f32_to_fp8_e4m3_rows(u_chunk)
            U_fp8[r0 : r0 + nr] = q_chunk
            U_scale[r0 : r0 + nr] = s_chunk

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"NCPCA001")
        f.write(struct.pack("<iii", vocab, dim, r))
        f.write(V_r_bf16.tobytes())
        f.write(U_fp8.tobytes())
        f.write(U_scale.tobytes())

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[pca] Wrote {args.out} ({size_mb:.2f} MiB) — ready for --pca-sidecar!")


if __name__ == "__main__":
    main()
