"""Reusable H3 sparse-attention diagnostic.

Run from PyCharm in the normal wan_312_triton32 environment. Uses synthetic
CUDA tensors only; no model weights, Flask, generation, or file writes.

Compares 190 vs 225 spatial tokens/frame at the same 90-frame geometry.
Measures route construction, INT8 Q/K/V quantization, and the native sparse
attention call separately. The first native call includes one-time setup and
is excluded from the timed medians.
"""
from __future__ import annotations

import json
import statistics
import time

import torch
import exp_vdn_sparse_attention as router
from engine.h3_sparse_native import int8_attention as native


# ----------------------------- CONFIG ---------------------------------
DISPLAY_FRAMES = 90
FPS = 24
TEXT_ROWS = 23
VIDEO_BUDGETS = (0.15, 0.20, 0.25, 0.30)
WINDOW_RADIUS = 1
WARM_RUNS = 3
TOKENS_PER_FRAME_CASES = (190, 225)
RUN_NATIVE_SELFTEST_ONLY = False  # Set True to verify production 64Q x 32KV validation.
# ----------------------------------------------------------------------


def median_time(fn, runs=WARM_RUNS):
    values = []
    result = None
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        values.append(time.perf_counter() - start)
    return result, [round(x, 4) for x in values]


def run_case(tokens_per_frame: int, latent_frames: int, audio_rows: int, video_budget: float) -> dict:
    video_start = TEXT_ROWS + audio_rows
    sequence = video_start + latent_frames * tokens_per_frame
    device = torch.device("cuda")

    # Synthetic float32 Q/K/V, matching the diagnostic's previous dtype.
    q = torch.randn((1, 56, sequence, 128), device=device, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    torch.cuda.synchronize()

    route, route_times = median_time(lambda: router.build_frame_aware_route(
        q, k, video_start=video_start,
        tokens_per_frame=tokens_per_frame,
        video_budget=video_budget, window_radius=WINDOW_RADIUS,
    ))

    # One setup/warm-up call, then time quantization independently.
    carrier = native.prequantize_int8_attention(q, k, v, cta_k=64)
    torch.cuda.synchronize()
    carrier, quant_times = median_time(
        lambda: native.prequantize_int8_attention(q, k, v, cta_k=64)
    )

    # One untimed native call warms the DLL/kernel path.
    native.block_sparse_int8_attention_from_prequantized(
        carrier, route, output_layout=native.OUTPUT_NHD,
        validate_geometry=False,
    )
    torch.cuda.synchronize()
    _, attention_times = median_time(lambda:
        native.block_sparse_int8_attention_from_prequantized(
            carrier, route, output_layout=native.OUTPUT_NHD,
            validate_geometry=False,
        )
    )

    q0 = (video_start + 63) // 64
    video_counts = route.counts[..., q0:].to(torch.float32)
    result = {
        "tokens_per_frame": tokens_per_frame,
        "video_budget": video_budget,
        "sequence_rows": sequence,
        "video_query_tiles": int(route.counts.shape[-1] - q0),
        "key_tiles_total": int((sequence + 31) // 32),
        "selected_key_tiles_per_video_query_avg": round(
            float(video_counts.mean().item()), 2
        ),
        "selected_key_tiles_per_video_query_max": int(
            route.counts[..., q0:].max().item()
        ),
        "route_build_s": route_times,
        "route_build_median_s": round(statistics.median(route_times), 4),
        "int8_qkv_quantize_s": quant_times,
        "int8_qkv_quantize_median_s": round(statistics.median(quant_times), 4),
        "native_sparse_attention_s": attention_times,
        "native_sparse_attention_median_s": round(
            statistics.median(attention_times), 4
        ),
    }

    del carrier, route, q, k, v, video_counts
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return result


def coarsen_kv_32_to_64(route):
    absolute = route.to_absolute()
    indices = absolute.indices.to(torch.int64)
    counts = absolute.counts.to(torch.int64)
    b, h, nq, slots = indices.shape
    old_tiles = int(route.indices.shape[-1])
    new_tiles = (old_tiles + 1) // 2
    live = torch.arange(slots, device=indices.device).view(1,1,1,-1) < counts.unsqueeze(-1)
    hits = torch.zeros((b,h,nq,new_tiles), dtype=torch.int32, device=indices.device)
    hits.scatter_add_(-1, (indices // 2).clamp(0,new_tiles-1), live.to(torch.int32))
    selected = hits > 0
    candidates = torch.arange(new_tiles, dtype=torch.int32, device=indices.device)
    packed = torch.where(selected, candidates.view(1,1,1,-1), torch.full((),new_tiles,dtype=torch.int32,device=indices.device)).sort(-1).values
    new_counts = selected.sum(-1,dtype=torch.int32)
    return native.BlockSparseRoute(packed.contiguous(),new_counts.contiguous(),64,64,'absolute')

def run_geometry_case():
    tpf, budget = 225, 0.15
    latent = ((DISPLAY_FRAMES-5)//17)*5+2
    audio = round(DISPLAY_FRAMES/FPS*40.0)*2
    video_start = TEXT_ROWS + audio
    sequence = video_start + latent*tpf
    q = torch.randn((1,56,sequence,128),device='cuda',dtype=torch.float32)
    k, v = torch.randn_like(q), torch.randn_like(q)
    route32 = router.build_frame_aware_route(q,k,video_start=video_start,tokens_per_frame=tpf,video_budget=budget,window_radius=WINDOW_RADIUS)
    carrier = native.prequantize_int8_attention(q,k,v,cta_k=64)
    def bench(route,label):
        native.block_sparse_int8_attention_from_prequantized(carrier,route,output_layout=native.OUTPUT_NHD,validate_geometry=False)
        torch.cuda.synchronize()
        _, times = median_time(lambda: native.block_sparse_int8_attention_from_prequantized(carrier,route,output_layout=native.OUTPUT_NHD,validate_geometry=False))
        return {'geometry':label,'median_s':round(statistics.median(times),4),'runs_s':times,'route_slots':int(route.counts.float().mean().item())}
    results = [bench(route32,'64Qx32KV')]
    route64 = coarsen_kv_32_to_64(route32)
    for qt,kt in ((64,64),(128,64)):
        try:
            candidate = route64 if qt == 64 else native._coarsen_64q_route_to_128q(route64,(sequence+63)//64)
            item = bench(candidate,f'{qt}Qx{kt}KV')
            item['available'] = True
            results.append(item)
        except Exception as exc:
            results.append({'geometry':f'{qt}Qx{kt}KV','available':False,'reason':type(exc).__name__})
    del carrier,route32,route64,q,k,v
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return {'tokens_per_frame':tpf,'video_budget':budget,'results':results}

def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if RUN_NATIVE_SELFTEST_ONLY:
        from engine.h3_sparse_native import attention, selftest
        passed, detail = selftest._load_result(torch.device("cuda"), force=True)
        smoke = None
        smoke_error = None
        if passed:
            try:
                smoke = attention.smoke_test()
            except Exception as exc:
                smoke_error = f"{type(exc).__name__}: {exc}"
        compact = {
            key: detail.get(key)
            for key in (
                "int8_vs_sdpa_rel_l2",
                "dense_int8_passed",
                "full_route_numerical_health",
                "full_route_passed",
                "production_sparse_passed",
                "geometry_errors",
                "error",
            )
            if key in detail
        }
        print(json.dumps({
            "status": "PASS" if passed and smoke and smoke.get("passed") else "FAIL",
            "test": "native self-test + validated production 64Q x 32KV smoke",
            "device": torch.cuda.get_device_name(0),
            "selftest": compact,
            "production_smoke": smoke,
            "smoke_error": smoke_error,
        }, separators=(",", ":")), flush=True)
        return

    latent_frames = ((DISPLAY_FRAMES - 5) // 17) * 5 + 2
    audio_rows = round(DISPLAY_FRAMES / float(FPS) * 40.0) * 2

    # Sweep route budget at both geometries, rebuilding the route for each case.
    cases = []
    for tokens_per_frame in TOKENS_PER_FRAME_CASES:
        for video_budget in VIDEO_BUDGETS:
            router._ROUTE_GEOMETRY_CACHE.clear()
            router._ROUTE_CACHE_MISS_REPORTED = False
            router._ROUTE_CACHE_HIT_REPORTED = False
            cases.append(run_case(tokens_per_frame, latent_frames, audio_rows, video_budget))

    geometry_sweep = run_geometry_case()
    print(json.dumps({
        "status": "PASS",
        "test": "synthetic H3 route + INT8 quantization + native sparse attention",
        "device": torch.cuda.get_device_name(0),
        "display_frames": DISPLAY_FRAMES,
        "latent_frames": latent_frames,
        "text_rows": TEXT_ROWS,
        "audio_rows": audio_rows,
        "video_budgets": VIDEO_BUDGETS,
        "warm_runs": WARM_RUNS,
        "cases": cases,
        "native_geometry_sweep": geometry_sweep,
        "note": "Synthetic timings isolate stages; not end-to-end generation timings.",
    }, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
