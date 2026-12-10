#!/usr/bin/env python3
"""Representative Q4_K transformer projection tile benchmark.

Benchmarks the four real block-0 transformer matrices (QKV, attention output,
FC1 and FC2), not just FC1. Token counts are configurable so they can match
the live PROJECTION_TOKENS profile from test_app.py.

Run:
    python projection_tile_bench.py
    python projection_tile_bench.py --tokens 768
    python projection_tile_bench.py --tokens 384,768,1536 --repeats 3

This is a projection microbenchmark: it measures GGUF row reads, Q4_K decode,
FP32 matmul, wall time and peak CUDA allocation. It does not claim full-video
speedup and does not include attention or LoRA adapter math.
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
from engine.h3_stream_linear import (
    CUDA_MIN_ROW_TILE,
    GGUF,
    TiledGGUFLinear,
    TYPE_Q4_K,
)


PROJECTIONS = {
    "qkv": "blocks.0.attn.qkv_proj.weight",
    "out": "blocks.0.attn.out_proj.weight",
    "fc1": "blocks.0.mlp.fc1.weight",
    "fc2": "blocks.0.mlp.fc2.weight",
}
ROW_TILES = (128, 256, 512, 1024)


def parse_tokens(value: str) -> tuple[int, ...]:
    try:
        values = tuple(dict.fromkeys(int(part.strip()) for part in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--tokens must be comma-separated integers") from exc
    if not values or any(token < 1 for token in values):
        raise argparse.ArgumentTypeError("Every token count must be positive")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens",
        type=parse_tokens,
        default=(256, 512, 1024),
        help="Comma-separated activation token counts; default: 256,512,1024",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--projections",
        default="qkv,out,fc1,fc2",
        help="Comma-separated projection names: qkv,out,fc1,fc2",
    )
    parser.add_argument(
        "--gguf",
        type=Path,
        default=SETTINGS.model_path.with_name(
            SETTINGS.model_path.name.replace("Q3_K", "Q4_K")
        ),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    selected = tuple(part.strip().lower() for part in args.projections.split(","))
    unknown = sorted(set(selected) - set(PROJECTIONS))
    if unknown or not selected:
        raise ValueError(f"Unknown/empty projection selection: {unknown or selected}")

    device = torch.device("cuda:0")
    torch.manual_seed(1234)
    gguf = GGUF(str(args.gguf))
    try:
        for name in selected:
            tensor_name = PROJECTIONS[name]
            if tensor_name not in gguf.tensors:
                raise KeyError(f"Missing tensor: {tensor_name}")
            tensor = gguf.tensors[tensor_name]
            if tensor.ggml_type != TYPE_Q4_K:
                raise RuntimeError(
                    f"{tensor_name} is GGML type {tensor.ggml_type}, expected Q4_K"
                )

        print(json.dumps({
            "event": "start",
            "gpu": torch.cuda.get_device_name(0),
            "checkpoint": str(args.gguf),
            "baseline_cuda_min_row_tile": CUDA_MIN_ROW_TILE,
            "projections": {
                name: {
                    "tensor": PROJECTIONS[name],
                    "shape": [
                        gguf.tensors[PROJECTIONS[name]].output_rows,
                        gguf.tensors[PROJECTIONS[name]].input_width,
                    ],
                }
                for name in selected
            },
            "tokens": list(args.tokens),
            "repeats": args.repeats,
            "row_tiles": list(ROW_TILES),
            "dtype": "float32",
        }), flush=True)

        for tokens in args.tokens:
            for name in selected:
                tensor_name = PROJECTIONS[name]
                tensor = gguf.tensors[tensor_name]
                activation = torch.randn(
                    (tokens, tensor.input_width),
                    device=device,
                    dtype=torch.float32,
                )
                baseline_cpu = None

                for row_tile in ROW_TILES:
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    linear = TiledGGUFLinear(
                        gguf,
                        tensor_name,
                        device=str(device),
                        row_tile=row_tile,
                    )
                    linear.profile_tile_stages = True

                    warm = linear(activation)
                    if not torch.isfinite(warm).all().item():
                        raise FloatingPointError(
                            f"Non-finite warmup: {name}, tokens={tokens}, tile={row_tile}"
                        )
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
                                f"Non-finite output: {name}, tokens={tokens}, tile={row_tile}"
                            )
                        result_cpu = result.detach().cpu()
                        stage = dict(linear.last_tile_profile)
                        del result

                    if baseline_cpu is None:
                        baseline_cpu = result_cpu
                        max_diff = 0.0
                    else:
                        max_diff = float(
                            (result_cpu - baseline_cpu).abs().max().item()
                        )

                    print(json.dumps({
                        "event": "result",
                        "projection": name,
                        "tensor": tensor_name,
                        "shape": [tensor.output_rows, tensor.input_width],
                        "tokens": tokens,
                        "row_tile": row_tile,
                        "effective_row_tile": stage["row_tile"],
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
                    if row_tile == ROW_TILES[0]:
                        # Keep the 128-row reference only for this projection/token
                        # pair; release it before moving to the next pair.
                        pass
                    torch.cuda.empty_cache()
                    gc.collect()

                del baseline_cpu, activation

        print(json.dumps({"event": "complete", "status": "PASS"}), flush=True)
    finally:
        gguf.close()


if __name__ == "__main__":
    main()
