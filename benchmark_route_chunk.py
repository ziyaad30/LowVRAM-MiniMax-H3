"""Compare exact-chunked router query chunk sizes without loading the H3 model.

Run from the repository root:
    python benchmark_route_chunk.py
Optional:
    python benchmark_route_chunk.py --frames 90 --tokens-per-frame 190 --repeats 3
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from exp_vdn_sparse_attention import build_frame_aware_route


def timed_route(q, k, *, video_start, tokens_per_frame, frames, budget, chunk):
    samples = []
    result = None
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = build_frame_aware_route(
            q, k,
            video_start=video_start,
            tokens_per_frame=tokens_per_frame,
            video_budget=budget,
            window_radius=1,
            query_chunk=chunk,
        )
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return result, statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--tokens-per-frame", type=int, default=190)
    parser.add_argument("--budget", type=float, default=0.30)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    if args.frames < 2 or args.tokens_per_frame < 1 or args.repeats < 1:
        raise SystemExit("frames >= 2, tokens-per-frame >= 1, repeats >= 1 required.")

    torch.manual_seed(1234)
    video_start = 96
    seq = video_start + args.frames * args.tokens_per_frame
    # Float32 matches the current H3 Q/K routing input dtype.
    q = torch.randn((1, 56, seq, 128), device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)

    results = {}
    routes = {}
    for chunk in (16, 64):
        # One warm-up, then a short median timing run.
        build_frame_aware_route(
            q, k, video_start=video_start,
            tokens_per_frame=args.tokens_per_frame,
            video_budget=args.budget, window_radius=1,
            query_chunk=chunk,
        )
        times = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            route = build_frame_aware_route(
                q, k, video_start=video_start,
                tokens_per_frame=args.tokens_per_frame,
                video_budget=args.budget, window_radius=1,
                query_chunk=chunk,
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        routes[chunk] = route
        results[str(chunk)] = round(statistics.median(times), 4)

    exact = (
        torch.equal(routes[16].indices, routes[64].indices)
        and torch.equal(routes[16].counts, routes[64].counts)
    )
    if not exact:
        raise RuntimeError("ROUTE PARITY FAILED: chunk 16 and 64 selected different keys.")

    t16, t64 = results["16"], results["64"]
    print(json.dumps({
        "device": torch.cuda.get_device_name(0),
        "shape": [1, 56, seq, 128],
        "frames": args.frames,
        "tokens_per_frame": args.tokens_per_frame,
        "budget": args.budget,
        "route_ms_chunk16": round(t16 * 1000, 2),
        "route_ms_chunk64": round(t64 * 1000, 2),
        "speedup": round(t16 / t64, 3) if t64 else None,
        "route_parity": "PASS",
        "runtime_default_chunk": 64,
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
