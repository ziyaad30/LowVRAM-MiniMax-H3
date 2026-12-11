#!/usr/bin/env python3
"""Profile the existing streamed Q4_K CUDA projection by stage.

Read-only benchmark; does not change the inference engine.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from management.settings import SETTINGS
from engine.h3_stream_linear import GGUF, TiledGGUFLinear, TYPE_Q4_K


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", default=str(
        SETTINGS.model_path.with_name("minimax_h3_fl2va_pruned-Q4_K.gguf")
    ))
    parser.add_argument("--tensor", default="blocks.0.mlp.fc1.weight")
    parser.add_argument("--tokens", type=int, default=5453)
    parser.add_argument("--row-tile", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(0)

    with GGUF(args.gguf) as gguf:
        if args.tensor not in gguf.tensors:
            raise KeyError(f"Missing tensor: {args.tensor}")
        tensor = gguf.tensors[args.tensor]
        if tensor.ggml_type != TYPE_Q4_K:
            raise ValueError(f"{args.tensor} is not Q4_K")

        rng = np.random.default_rng(20261211)
        x = torch.from_numpy(rng.standard_normal(
            (args.tokens, tensor.input_width), dtype=np.float32
        ))

        linear = TiledGGUFLinear(
            gguf, args.tensor, device="cuda:0",
            row_tile=args.row_tile, token_tile=16,
        )
        linear.profile_tile_stages = True

        # Warm up allocator and CUDA kernels; discard this profile.
        y = linear(x)
        torch.cuda.synchronize()
        del y

        samples = []
        for _ in range(max(1, args.repeats)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            y = linear(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            p = linear.last_tile_profile
            read, decode, matmul = p["read"], p["decode"], p["matmul"]
            samples.append({
                "total_s": elapsed,
                "mmap_read_call_s": read,
                "h2d_plus_q4k_decode_s": decode,
                "matmul_s": matmul,
                "unaccounted_s": max(0.0, elapsed - read - decode - matmul),
                "tiles": int(np.ceil(tensor.output_rows / linear.row_tile)),
                "peak_cuda_mb": torch.cuda.max_memory_allocated() / 1048576,
            })
            del y

        def median(key):
            return round(float(np.median([s[key] for s in samples])), 4)

        print(json.dumps({
            "status": "PASS",
            "tensor": args.tensor,
            "tokens": args.tokens,
            "input_width": tensor.input_width,
            "output_rows": tensor.output_rows,
            "row_tile": linear.row_tile,
            "samples": [{k: round(v, 4) if isinstance(v, float) else v
                         for k, v in sample.items()} for sample in samples],
            "median": {
                "total_s": median("total_s"),
                "mmap_read_call_s": median("mmap_read_call_s"),
                "h2d_plus_q4k_decode_s": median("h2d_plus_q4k_decode_s"),
                "matmul_s": median("matmul_s"),
                "unaccounted_s": median("unaccounted_s"),
                "peak_cuda_mb": median("peak_cuda_mb"),
            },
        }, separators=(",", ":")))


if __name__ == "__main__":
    main()
