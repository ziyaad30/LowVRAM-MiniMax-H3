"""Reusable H3 route-construction diagnostic.

Run this file directly from PyCharm. It does NOT load model weights, start Flask,
run a generation, load the native attention DLL, or write files. It benchmarks
only exp_vdn_sparse_attention.build_frame_aware_route() with synthetic CUDA Q/K.

Edit the CONFIG values below to match a different T2V canvas/frame count.
"""
from __future__ import annotations

import json
import statistics
import time

import torch
import exp_vdn_sparse_attention as router


# ----------------------------- CONFIG ---------------------------------
WIDTH = 608
HEIGHT = 320
DISPLAY_FRAMES = 90
FPS = 24
TEXT_ROWS = 23
VIDEO_BUDGET = 0.30
WINDOW_RADIUS = 1
WARM_RUNS = 3
PROFILE_MEMORY = True
# ----------------------------------------------------------------------


def mib(value: int | float) -> float:
    return round(float(value) / (1024 * 1024), 2)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; this diagnostic measures CUDA route construction.")
    if WIDTH % 32 or HEIGHT % 32:
        raise ValueError("WIDTH and HEIGHT must be multiples of 32.")
    if DISPLAY_FRAMES < 5 or (DISPLAY_FRAMES - 5) % 17:
        raise ValueError("DISPLAY_FRAMES must follow H3 frame geometry: 5 + 17*n.")

    device = torch.device("cuda")
    latent_frames = ((DISPLAY_FRAMES - 5) // 17) * 5 + 2
    tokens_per_frame = (WIDTH // 32) * (HEIGHT // 32)
    audio_tokens = round(DISPLAY_FRAMES / float(FPS) * 40.0) * 2
    video_start = TEXT_ROWS + audio_tokens
    sequence = video_start + latent_frames * tokens_per_frame

    # Match the [B,H,S,D] layout passed into the route builder by the
    # experimental attention wrapper. Q/K are the only synthetic inputs.
    q = torch.randn((1, 56, sequence, 128), device=device, dtype=torch.float32)
    k = torch.randn_like(q)
    torch.cuda.synchronize()

    router._ROUTE_GEOMETRY_CACHE.clear()
    router._ROUTE_CACHE_MISS_REPORTED = False
    router._ROUTE_CACHE_HIT_REPORTED = False

    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    route = router.build_frame_aware_route(
        q, k,
        video_start=video_start,
        tokens_per_frame=tokens_per_frame,
        video_budget=VIDEO_BUDGET,
        window_radius=WINDOW_RADIUS,
    )
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - t0
    cold_peak_delta = torch.cuda.max_memory_allocated() - baseline_allocated

    del route
    torch.cuda.synchronize()
    warm_times = []
    for _ in range(WARM_RUNS):
        t0 = time.perf_counter()
        route = router.build_frame_aware_route(
            q, k,
            video_start=video_start,
            tokens_per_frame=tokens_per_frame,
            video_budget=VIDEO_BUDGET,
            window_radius=WINDOW_RADIUS,
        )
        torch.cuda.synchronize()
        warm_times.append(time.perf_counter() - t0)
        del route

    # One profiler pass identifies which individual PyTorch ops allocate the
    # most CUDA memory. It is diagnostic only and is not included in timings.
    memory_ops = []
    profiler_error = None
    if PROFILE_MEMORY:
        try:
            activities = [torch.profiler.ProfilerActivity.CPU,
                          torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
            ) as prof:
                route = router.build_frame_aware_route(
                    q, k,
                    video_start=video_start,
                    tokens_per_frame=tokens_per_frame,
                    video_budget=VIDEO_BUDGET,
                    window_radius=WINDOW_RADIUS,
                )
                torch.cuda.synchronize()
            rows = sorted(
                prof.key_averages(),
                key=lambda row: max(
                    int(getattr(row, "self_cuda_memory_usage", 0)),
                    int(getattr(row, "self_device_memory_usage", 0)),
                ),
                reverse=True,
            )
            for row in rows[:8]:
                amount = max(
                    int(getattr(row, "self_cuda_memory_usage", 0)),
                    int(getattr(row, "self_device_memory_usage", 0)),
                )
                if amount > 0:
                    memory_ops.append({
                        "op": row.key,
                        "self_cuda_alloc_mib": mib(amount),
                        "calls": row.count,
                    })
            del route
        except Exception as exc:
            profiler_error = f"{type(exc).__name__}: {exc}"

    # Sizes of the dense route tensors created by the current implementation.
    batch_heads = 56
    q_tiles = (sequence + 63) // 64
    k_tiles = (sequence + 31) // 32
    video_q_tiles = q_tiles - (video_start + 63) // 64
    video_k_tiles = k_tiles - (video_start + 31) // 32
    dense_sizes = {
        "optional_bool": batch_heads * video_q_tiles * video_k_tiles,
        "optional_counts_int32": batch_heads * video_q_tiles * video_k_tiles * 4,
        "all_ids_int64": batch_heads * video_q_tiles * k_tiles * 8,
        "all_mask_bool": batch_heads * video_q_tiles * k_tiles,
        "sorted_ids_int64": batch_heads * video_q_tiles * k_tiles * 8,
        "safe_ids_int64": batch_heads * video_q_tiles * k_tiles * 8,
        "deltas_int32": batch_heads * video_q_tiles * k_tiles * 4,
        "dense_idx_clone_int32": batch_heads * q_tiles * k_tiles * 4,
    }
    dense_sizes_mib = {
        name: mib(size) for name, size in dense_sizes.items()
    }

    result = {
        "status": "PASS",
        "test": "frame-aware route construction only",
        "device": torch.cuda.get_device_name(0),
        "geometry": {
            "canvas": f"{WIDTH}x{HEIGHT}",
            "display_frames": DISPLAY_FRAMES,
            "latent_frames": latent_frames,
            "tokens_per_frame": tokens_per_frame,
            "text_rows": TEXT_ROWS,
            "audio_rows": audio_tokens,
            "video_start": video_start,
            "sequence_rows": sequence,
            "q_tiles_64": q_tiles,
            "k_tiles_32": k_tiles,
            "video_q_tiles": video_q_tiles,
            "video_k_tiles": video_k_tiles,
        },
        "timing": {
            "cold_route_s": round(cold_s, 4),
            "warm_route_median_s": round(statistics.median(warm_times), 4),
            "warm_runs_s": [round(x, 4) for x in warm_times],
            "cold_peak_extra_mib": mib(cold_peak_delta),
        },
        "dense_route_tensor_sizes_mib": dense_sizes_mib,
        "profiler_top_cuda_allocations": memory_ops,
    }
    if profiler_error:
        result["profiler_note"] = profiler_error

    print(json.dumps(result, separators=(",", ":")), flush=True)
    del q, k
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
