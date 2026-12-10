#!/usr/bin/env python3
"""Short Q4_K FC1 row-tile benchmark; no video generation or output files.

Run: python projection_tile_bench.py
Tests the actual block-0 FC1 GGUF tensor on CUDA with identical activations,
then compares row tiles 128/256/512/1024. This isolates tile sizing before
attempting a fused Q4_K decode+matmul kernel.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from management.settings import SETTINGS
from engine.h3_stream_linear import GGUF, TiledGGUFLinear, TYPE_Q4_K


TENSOR_NAME = "blocks.0.mlp.fc1.weight"
ROW_TILES = (128, 256, 512, 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--gguf", type=Path, default=SETTINGS.model_path.with_name(
        SETTINGS.model_path.name.replace("Q3_K", "Q4_K")
    ))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    if args.tokens < 1 or args.repeats < 1:
        raise ValueError("--tokens and --repeats must be positive")

    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    gguf = GGUF(str(args.gguf))
    try:
        if TENSOR_NAME not in gguf.tensors:
            raise KeyError(f"Missing tensor: {TENSOR_NAME}")
        tensor = gguf.tensors[TENSOR_NAME]
        if tensor.ggml_type != TYPE_Q4_K:
            raise RuntimeError(
                f"{TENSOR_NAME} is GGML type {tensor.ggml_type}, expected Q4_K"
            )

        activation = torch.randn(
            (args.tokens, tensor.input_width),
            device=device,
            dtype=torch.float32,
        )
        baseline = None
        print(json.dumps({
            "event": "start",
            "gpu": torch.cuda.get_device_name(0),
            "tensor": TENSOR_NAME,
            "shape": [tensor.output_rows, tensor.input_width],
            "tokens": args.tokens,
            "repeats": args.repeats,
            "row_tiles": list(ROW_TILES),
        }), flush=True)

        for row_tile in ROW_TILES:
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.reset_peak_memory_stats(device)
            linear = TiledGGUFLinear(
                gguf, TENSOR_NAME, device=str(device), row_tile=row_tile
            )
            linear.profile_tile_stages = True

            warm = linear(activation)
            if not torch.isfinite(warm).all().item():
                raise FloatingPointError(f"Non-finite output at row_tile={row_tile}")
            del warm
            torch.cuda.synchronize(device)

            walls = []
            stage = None
            result_cpu = None
            for _ in range(args.repeats):
                started = time.perf_counter()
                result = linear(activation)
                torch.cuda.synchronize(device)
                walls.append(time.perf_counter() - started)
                if not torch.isfinite(result).all().item():
                    raise FloatingPointError(
                        f"Non-finite output at row_tile={row_tile}"
                    )
                result_cpu = result.detach().cpu()
                stage = dict(linear.last_tile_profile)
                del result

            if baseline is None:
                baseline = result_cpu
                max_diff = 0.0
            else:
                max_diff = float((result_cpu - baseline).abs().max().item())

            print(json.dumps({
                "event": "result",
                "row_tile": row_tile,
                "wall_median_s": round(statistics.median(walls), 4),
                "read_s": round(stage["read"], 4),
                "decode_s": round(stage["decode"], 4),
                "matmul_s": round(stage["matmul"], 4),
                "peak_cuda_mb": round(
                    torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1
                ),
                "max_abs_diff_vs_128": round(max_diff, 7),
            }), flush=True)

            del linear, result_cpu
            torch.cuda.empty_cache()
            gc.collect()

        print(json.dumps({"event": "complete", "status": "PASS"}), flush=True)
    finally:
        gguf.close()


if __name__ == "__main__":
    main()
