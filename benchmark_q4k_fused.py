#!/usr/bin/env python3
"""Experimental fused Q4_K decode + projection benchmark.

This is an opt-in microbenchmark only. It does not modify the H3 inference path.
It streams compressed GGUF row tiles and decodes Q4_K values inside a Triton
matrix-multiply kernel, avoiding the intermediate FP32 weight matrix.

Run:
    python benchmark_q4k_fused.py --tokens 5453 --tensor blocks.0.mlp.fc1.weight
    python benchmark_q4k_fused.py --tokens 5453 --tensor blocks.0.attn.qkv_proj.weight

Requires a CUDA-capable Triton installation and a Q4_K GGUF checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import torch
import triton
import triton.language as tl

from management.settings import SETTINGS
from engine.h3_stream_linear import GGUF, TiledGGUFLinear, TYPE_Q4_K


@triton.jit
def _q4k_fused_mm(
    X, PACKED, Y,
    TOKENS: tl.constexpr, IN_WIDTH: tl.constexpr,
    ROWS: tl.constexpr, OUTPUT_ROWS: tl.constexpr, ROW_START: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    mt = pid_m * BM + tl.arange(0, BM)
    nr = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, IN_WIDTH, BK):
        k = k0 + kk
        x = tl.load(
            X + mt[:, None] * IN_WIDTH + k[None, :],
            (mt[:, None] < TOKENS) & (k[None, :] < IN_WIDTH),
            other=0.0,
        )

        block = k // 256
        within = k % 256
        group = within // 64
        half = (within % 64) // 32
        lane = within % 32
        scale_index = group * 2 + half

        base = nr[None, :] * ROW_BYTES + block[:, None] * 144
        d0 = tl.load(PACKED + base + 0, nr[None, :] < ROWS, other=0).to(tl.uint16)
        d1 = tl.load(PACKED + base + 1, nr[None, :] < ROWS, other=0).to(tl.uint16)
        m0 = tl.load(PACKED + base + 2, nr[None, :] < ROWS, other=0).to(tl.uint16)
        m1 = tl.load(PACKED + base + 3, nr[None, :] < ROWS, other=0).to(tl.uint16)
        d_bits = d0 | (d1 << 8)
        m_bits = m0 | (m1 << 8)
        d = tl.cast(d_bits, tl.float16, bitcast=True).to(tl.float32)
        dmin = tl.cast(m_bits, tl.float16, bitcast=True).to(tl.float32)

        s0 = tl.load(PACKED + base + 4 + scale_index[:, None], nr[None, :] < ROWS, other=0).to(tl.int32)
        s_hi = tl.load(PACKED + base + 4 + (scale_index + 4)[:, None], nr[None, :] < ROWS, other=0).to(tl.int32)
        safe_scale_lo = tl.maximum(scale_index - 4, 0)
        s_lo = tl.load(PACKED + base + 4 + safe_scale_lo[:, None], nr[None, :] < ROWS, other=0).to(tl.int32)

        scale = tl.where(
            scale_index[:, None] < 4,
            s0 & 63,
            (s_hi & 15) | ((s_lo >> 6) << 4),
        )
        minimum = tl.where(
            scale_index[:, None] < 4,
            s_hi & 63,
            (s_hi >> 4) | ((s0 >> 6) << 4),
        )

        qbyte = tl.load(
            PACKED + base + 16 + group[:, None] * 32 + lane[:, None],
            nr[None, :] < ROWS,
            other=0,
        ).to(tl.int32)
        q = tl.where(half[:, None] == 0, qbyte & 15, qbyte >> 4)
        w = (d * scale.to(tl.float32)) * q.to(tl.float32) - (dmin * minimum.to(tl.float32))
        w = tl.where(k[:, None] < IN_WIDTH, w, 0.0)
        acc += tl.dot(x, w, input_precision="ieee")

    out_nr = ROW_START + nr
    tl.store(Y + mt[:, None] * OUTPUT_ROWS + out_nr[None, :], acc,
             (mt[:, None] < TOKENS) & (nr[None, :] < ROWS) & (out_nr[None, :] < OUTPUT_ROWS))


@torch.inference_mode()
def fused_projection(gguf, name: str, x: torch.Tensor, row_tile: int = 128, bm: int = 16, bn: int = 16, bk: int = 32):
    tensor = gguf.tensors[name]
    if tensor.ggml_type != TYPE_Q4_K:
        raise ValueError(f"{name} is not Q4_K (type={tensor.ggml_type})")
    if tensor.input_width % 256:
        raise ValueError("Q4_K input width must be divisible by 256")
    device = x.device
    tokens = x.shape[0]
    output = torch.empty((tokens, tensor.output_rows), device=device, dtype=torch.float32)
    row_bytes = (tensor.input_width // 256) * 144
    for first in range(0, tensor.output_rows, row_tile):
        rows = min(row_tile, tensor.output_rows - first)
        raw = gguf.read_tensor_rows(name, first, rows)
        try:
            packed_host = np.frombuffer(raw, dtype=np.uint8).copy()
        finally:
            raw.release()
        packed = torch.from_numpy(packed_host).to(device)
        _q4k_fused_mm[(triton.cdiv(tokens, bm), triton.cdiv(rows, bn))](
            x, packed, output, tokens, tensor.input_width, rows,
            tensor.output_rows, first, row_bytes,
            bm, bn, bk, num_warps=4, num_stages=1,
        )
        del packed, packed_host
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", default=str(SETTINGS.model_path.with_name("minimax_h3_fl2va_pruned-Q4_K.gguf")), help="Q4_K H3 GGUF checkpoint path.")
    parser.add_argument("--tensor", default="blocks.0.mlp.fc1.weight")
    parser.add_argument("--tokens", type=int, default=5453)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--bm", type=int, default=16, help="Triton token tile.")
    parser.add_argument("--bn", type=int, default=16, help="Triton output-row tile.")
    parser.add_argument("--bk", type=int, default=32, help="Triton reduction tile.")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.manual_seed(20261211)
    torch.cuda.set_device(0)
    with GGUF(args.gguf) as gguf:
        if args.tensor not in gguf.tensors:
            raise KeyError(f"Missing tensor: {args.tensor}")
        t = gguf.tensors[args.tensor]
        x = torch.randn((args.tokens, t.input_width), device="cuda", dtype=torch.float32)
        reference = TiledGGUFLinear(
            gguf, args.tensor, device="cuda", row_tile=128
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        expected = reference(x)
        torch.cuda.synchronize()
        baseline_s = time.perf_counter() - t0

        # Warm up Triton compilation and verify numerical parity before timing.
        actual = fused_projection(gguf, args.tensor, x, args.row_tile, args.bm, args.bn, args.bk)
        torch.cuda.synchronize()
        max_abs = float((actual - expected).abs().max().item())
        scale = max(float(expected.abs().max().item()), 1.0)
        rel_max = max_abs / scale
        if not np.isfinite(rel_max) or rel_max > 2e-3:
            raise RuntimeError(f"Parity failed: max_abs={max_abs:.4g}, scaled_max={rel_max:.4g}")

        samples = []
        for _ in range(max(1, args.repeats)):
            del actual
            gc.collect()
            torch.cuda.synchronize()
            start = time.perf_counter()
            actual = fused_projection(gguf, args.tensor, x, args.row_tile, args.bm, args.bn, args.bk)
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
        print(json.dumps({
            "status": "PASS",
            "tensor": args.tensor,
            "tokens": args.tokens,
            "input_width": t.input_width,
            "output_rows": t.output_rows,
            "row_tile": args.row_tile,
            "triton_tile": [args.bm, args.bn, args.bk],
            "baseline_seconds": round(baseline_s, 4),
            "fused_seconds": [round(v, 4) for v in samples],
            "fused_median_seconds": round(float(np.median(samples)), 4),
            "speedup_vs_baseline": round(baseline_s / float(np.median(samples)), 3),
            "max_abs_error": max_abs,
            "scaled_max_error": rel_max,
            "peak_cuda_mb": round(torch.cuda.max_memory_allocated() / 1048576, 1),
        }, separators=(",", ":")))


if __name__ == "__main__":
    main()
