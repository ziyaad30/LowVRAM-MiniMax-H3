"""Experimental frame-aware sparse routing inspired by VDN-H3.

This module is isolated from the production attention implementation.
It keeps all non-video keys dense, guarantees a local video window plus
first/last-frame anchors, then spends the remaining video-key budget on
the existing pooled Q/K top-k router.
"""
from __future__ import annotations

import math
import os
import torch

from engine.h3_sparse_native import int8_attention as native


# Increase only after exact-route parity and on-device timing are verified.
ROUTE_QUERY_CHUNK = int(os.environ.get("H3_ROUTE_QUERY_CHUNK", "64"))
_ROUTE_RUNTIME_REPORTED = False
_ROUTE_GEOMETRY_CACHE = {}
_ROUTE_CACHE_MISS_REPORTED = False
_ROUTE_CACHE_HIT_REPORTED = False


def _get_route_geometry(seq, video_start, tokens_per_frame, window_radius, device):
    """Cache geometry-only tensors; Q/K-dependent scoring remains per call."""
    global _ROUTE_CACHE_MISS_REPORTED, _ROUTE_CACHE_HIT_REPORTED
    qt, kt = 64, 32
    nq, nk = math.ceil(seq / qt), math.ceil(seq / kt)
    q0, k0 = math.ceil(video_start / qt), math.ceil(video_start / kt)
    nframes = (seq - video_start) // tokens_per_frame
    cache_key = (
        device.type, device.index, seq, video_start,
        tokens_per_frame, window_radius,
    )
    cached = _ROUTE_GEOMETRY_CACHE.get(cache_key)
    if cached is not None:
        if not _ROUTE_CACHE_HIT_REPORTED:
            print(
                f"[H3 ROUTE] geometry cache HIT; entries={len(_ROUTE_GEOMETRY_CACHE)}",
                flush=True,
            )
            _ROUTE_CACHE_HIT_REPORTED = True
        return nq, nk, q0, k0, nk - k0, *cached

    key_ids = torch.arange(k0, nk, device=device, dtype=torch.long)
    key_lo = key_ids * kt
    key_hi = torch.minimum(key_lo + kt, torch.tensor(seq, device=device))
    frame_ids = torch.arange(nframes, device=device, dtype=torch.long)
    frame_lo = video_start + frame_ids * tokens_per_frame
    frame_hi = frame_lo + tokens_per_frame
    key_frame_overlap = (
        (key_lo[:, None] < frame_hi[None, :])
        & (key_hi[:, None] > frame_lo[None, :])
    )

    query_ids = torch.arange(q0, nq, device=device, dtype=torch.long)
    query_lo = query_ids * qt
    query_hi = torch.minimum(query_lo + qt, torch.tensor(seq, device=device))
    q_first = torch.div(query_lo - video_start, tokens_per_frame, rounding_mode="floor").clamp(0, nframes - 1)
    q_last = torch.div(query_hi - 1 - video_start, tokens_per_frame, rounding_mode="floor").clamp(0, nframes - 1)
    local_first = (q_first - window_radius).clamp(0, nframes - 1)
    local_last = (q_last + window_radius).clamp(0, nframes - 1)
    local_lo = video_start + local_first * tokens_per_frame
    local_hi = video_start + (local_last + 1) * tokens_per_frame
    local_keys = (key_lo[None, :] < local_hi[:, None]) & (key_hi[None, :] > local_lo[:, None])
    mandatory = local_keys | key_frame_overlap[:, 0][None, :] | key_frame_overlap[:, -1][None, :]
    mandatory_count = mandatory.sum(-1)
    cached = (key_ids, mandatory, mandatory_count)
    _ROUTE_GEOMETRY_CACHE[cache_key] = cached
    if not _ROUTE_CACHE_MISS_REPORTED:
        print(
            f"[H3 ROUTE] geometry cache MISS; built reusable masks; "
            f"entries={len(_ROUTE_GEOMETRY_CACHE)}",
            flush=True,
        )
        _ROUTE_CACHE_MISS_REPORTED = True
    return nq, nk, q0, k0, nk - k0, *cached


def build_frame_aware_route(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    video_start: int,
    tokens_per_frame: int,
    video_budget: float,
    window_radius: int = 1,
    query_chunk: int | None = None,
):
    """Build a native route using bounded global frame candidates plus local anchors."""
    if q.ndim != 4 or q.shape != k.shape:
        raise ValueError("Expected matching Q/K tensors shaped [B,H,S,D].")
    if q.shape[-1] != 128:
        raise ValueError("H3 head dimension must be 128.")
    b, heads, seq, _ = q.shape
    if not 0 <= int(video_start) < seq:
        raise ValueError("video_start must be inside the token sequence.")
    if isinstance(tokens_per_frame, bool) or int(tokens_per_frame) <= 0:
        raise ValueError("tokens_per_frame must be a positive integer.")
    if isinstance(window_radius, bool) or int(window_radius) < 0:
        raise ValueError("window_radius must be a non-negative integer.")
    if not math.isfinite(float(video_budget)) or not 0.05 <= float(video_budget) <= 1.0:
        raise ValueError("video_budget must be between 0.05 and 1.0.")

    # Retain query_chunk for call-site compatibility; bounded frame routing no longer uses it.
    if query_chunk is not None and (isinstance(query_chunk, bool) or int(query_chunk) != query_chunk or not 1 <= int(query_chunk) <= 128):
        raise ValueError("query_chunk must be an integer from 1 to 128 when supplied.")

    qt, kt = 64, 32
    video_start = int(video_start)
    tokens_per_frame = int(tokens_per_frame)
    window_radius = int(window_radius)
    video_tokens = seq - video_start
    if video_tokens % tokens_per_frame:
        raise ValueError(
            f"Video token count {video_tokens} is not divisible by "
            f"tokens_per_frame={tokens_per_frame}; refusing guessed frame boundaries."
        )

    nq, nk = math.ceil(seq / qt), math.ceil(seq / kt)
    q0, k0 = math.ceil(video_start / qt), math.ceil(video_start / kt)
    nvideo_keys = nk - k0
    if nvideo_keys <= 1 or float(video_budget) >= 1.0:
        dense = torch.arange(nk, device=q.device, dtype=torch.int32)
        delta = torch.cat((dense[:1], dense[1:] - dense[:-1]))
        idx = delta.view(1, 1, 1, -1).expand(b, heads, nq, -1).contiguous()
        counts = torch.full((b, heads, nq), nk, device=q.device, dtype=torch.int32)
        return native.BlockSparseRoute(idx, counts, qt, kt, "delta")

    nq, nk, q0, k0, nvideo_keys, key_ids, mandatory, cached_mandatory_count = (
        _get_route_geometry(seq, video_start, tokens_per_frame, window_radius, q.device)
    )

    # Score a bounded set of evenly spaced frame representatives instead of
    # every query tile against every video-key tile. The candidate count is
    # independent of clip length, so routing similarity work grows linearly
    # with the number of query tiles.
    def mean_pool(x, tile):
        full, rem = divmod(x.shape[-2], tile)
        parts = []
        if full:
            parts.append(
                x[..., :full * tile, :]
                .reshape(*x.shape[:-2], full, tile, x.shape[-1]).mean(-2)
            )
        if rem:
            parts.append(x[..., full * tile:, :].mean(-2, keepdim=True))
        return parts[0] if len(parts) == 1 else torch.cat(parts, -2)

    qs, ks = mean_pool(q, qt), mean_pool(k, kt)
    target_keep = max(1, min(nvideo_keys, math.ceil(float(video_budget) * nvideo_keys)))
    mandatory_bh = mandatory.view(1, 1, *mandatory.shape).expand(
        b, heads, -1, -1
    )
    mandatory_count = cached_mandatory_count.view(1, 1, -1).expand(
        b, heads, -1
    )
    optional_count = (target_keep - mandatory_count).clamp(min=0, max=nvideo_keys)
    max_optional = int(optional_count.max().item())
    optional = torch.zeros(
        (b, heads, mandatory.shape[0], mandatory.shape[1]),
        device=q.device, dtype=torch.bool,
    )
    if max_optional:
        nframes = video_tokens // tokens_per_frame
        sample_count = min(16, nframes)
        if sample_count == 1:
            sample_frames = [0]
        else:
            sample_frames = sorted({
                round(i * (nframes - 1) / (sample_count - 1))
                for i in range(sample_count)
            })
        sample_count = len(sample_frames)
        frame_topk = min(8, sample_count)
        max_tiles_per_frame = math.ceil((tokens_per_frame + kt - 1) / kt)
        tile_offsets = torch.arange(max_tiles_per_frame, device=q.device, dtype=torch.long)
        frame_tile_rows = []
        frame_key_rows = []
        for frame_id in sample_frames:
            frame_lo = video_start + frame_id * tokens_per_frame
            frame_hi = frame_lo + tokens_per_frame
            key_lo = max(k0, frame_lo // kt)
            key_hi = min(nk, math.ceil(frame_hi / kt))
            if key_hi <= key_lo:
                raise RuntimeError("A sampled frame has no overlapping video key tiles.")
            frame_key_rows.append(ks[..., key_lo:key_hi, :].mean(-2))
            tile_ids = key_lo + tile_offsets
            tile_ids = torch.where(
                tile_ids < key_hi, tile_ids - k0,
                torch.full_like(tile_ids, nvideo_keys),
            )
            frame_tile_rows.append(tile_ids)
        sampled_frame_keys = torch.stack(frame_key_rows, dim=-2)
        sampled_frame_tiles = torch.stack(frame_tile_rows, dim=0)

        video_queries = qs[:, :, q0:, :]
        frame_scores = torch.matmul(
            video_queries, sampled_frame_keys.transpose(-1, -2)
        )
        top_ids = torch.topk(frame_scores, k=frame_topk, dim=-1).indices
        frame_ranks = torch.arange(
            frame_topk, device=q.device, dtype=torch.long
        ).view(1, 1, 1, frame_topk, 1)
        selected_tiles = sampled_frame_tiles[top_ids]
        valid_tiles = (
            (frame_ranks < torch.div(
                optional_count[:, :, q0:] + max_tiles_per_frame - 1,
                max_tiles_per_frame,
                rounding_mode="floor",
            ).clamp(max=frame_topk).unsqueeze(-1).unsqueeze(-1))
            & (selected_tiles < nvideo_keys)
        )
        flat_ids = selected_tiles.reshape(b, heads, nq - q0, -1)
        flat_valid = valid_tiles.reshape(b, heads, nq - q0, -1)
        optional_counts = torch.zeros(
            (b, heads, nq - q0, nvideo_keys),
            device=q.device, dtype=torch.int32,
        )
        optional_counts.scatter_add_(
            -1, flat_ids.clamp(max=nvideo_keys - 1),
            flat_valid.to(torch.int32),
        )
        optional = optional_counts > 0
    keep_video = mandatory_bh | optional
    # Non-video keys remain dense, preserving text/audio and the partial tile
    # immediately before the video segment, exactly like the existing route.
    context_ids = torch.arange(k0, device=q.device, dtype=torch.long)
    context = context_ids.view(1, 1, 1, -1).expand(b, heads, nq - q0, -1)
    video_ids = key_ids.view(1, 1, 1, -1).expand(b, heads, nq - q0, -1)
    all_ids = torch.cat((context, video_ids), dim=-1)
    context_mask = torch.ones((b, heads, nq - q0, k0), device=q.device, dtype=torch.bool)
    all_mask = torch.cat((context_mask, keep_video), dim=-1)
    sentinel = torch.full_like(all_ids, nk)
    sorted_ids = torch.sort(torch.where(all_mask, all_ids, sentinel), dim=-1).values
    selected_count = all_mask.sum(-1)
    safe_ids = torch.where(sorted_ids < nk, sorted_ids, torch.zeros_like(sorted_ids))
    deltas = torch.zeros_like(safe_ids, dtype=torch.int32)
    deltas[..., 0] = safe_ids[..., 0].to(torch.int32)
    deltas[..., 1:] = (safe_ids[..., 1:] - safe_ids[..., :-1]).to(torch.int32)
    deltas = torch.where(
        torch.arange(deltas.shape[-1], device=q.device).view(1, 1, 1, -1) < selected_count[..., None],
        deltas, torch.zeros_like(deltas)
    )

    # Earlier query tiles are dense. Replace only video-query rows.
    dense_ids = torch.arange(nk, device=q.device, dtype=torch.int32)
    dense_delta = torch.cat((dense_ids[:1], dense_ids[1:] - dense_ids[:-1]))
    idx = dense_delta.view(1, 1, 1, -1).expand(b, heads, nq, -1).clone()
    counts = torch.full((b, heads, nq), nk, device=q.device, dtype=torch.int32)
    idx[:, :, q0:, :] = deltas
    counts[:, :, q0:] = selected_count.to(torch.int32)
    return native.BlockSparseRoute(idx.contiguous(), counts.contiguous(), qt, kt, "delta")


@torch.inference_mode()
def sparse_video_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    video_start: int, video_budget: float,
    tokens_per_frame: int, window_radius: int = 1,
):
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128:
        raise RuntimeError("Experimental sparse attention expects matching [tokens,56,128] Q/K/V.")
    if q.device.type != "cuda":
        raise RuntimeError("Experimental sparse attention requires CUDA.")
    qh = q.permute(1, 0, 2).unsqueeze(0).contiguous()
    kh = k.permute(1, 0, 2).unsqueeze(0).contiguous()
    vh = v.permute(1, 0, 2).unsqueeze(0).contiguous()
    global _ROUTE_RUNTIME_REPORTED
    if not _ROUTE_RUNTIME_REPORTED:
        print(
            f"[H3 ROUTE] frame-aware sparse router ACTIVE; "
            f"global_frame_candidates=16; max_selected_global_frames=8; q_shape={tuple(qh.shape)}",
            flush=True,
        )
        _ROUTE_RUNTIME_REPORTED = True
    route = build_frame_aware_route(
        qh, kh, video_start=video_start, tokens_per_frame=tokens_per_frame,
        video_budget=video_budget, window_radius=window_radius,
    )
    carrier = native.prequantize_int8_attention(qh, kh, vh, cta_k=64)
    out = native.block_sparse_int8_attention_from_prequantized(
        carrier, route, output_layout=native.OUTPUT_NHD, validate_geometry=False
    )[0]
    out = out.permute(1, 0, 2).to(q.dtype).contiguous()
    if out.shape != q.shape or not bool(torch.isfinite(out).all().item()):
        raise RuntimeError("Experimental frame-aware attention returned invalid output.")
    return out


@torch.inference_mode()
def smoke_test(tokens_per_frame: int, frames: int = 4, budget: float = 0.5, window_radius: int = 1):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    cap = tuple(torch.cuda.get_device_capability(0))
    if cap < (7, 5):
        raise RuntimeError(f"Experimental sparse attention requires SM75+; found {cap}.")
    from engine.h3_sparse_native import loader
    lib = loader.load()
    if int(lib.h3_int8_abi_version()) != 4:
        raise RuntimeError("Unexpected Kitchen DLL ABI.")
    # Include a small dense prefix to represent text/audio tokens.
    video_start = 96
    seq = video_start + int(tokens_per_frame) * int(frames)
    q = torch.randn((1, 56, seq, 128), device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    route = build_frame_aware_route(
        q, k, video_start=video_start, tokens_per_frame=tokens_per_frame,
        video_budget=budget, window_radius=window_radius,
    )
    decoded = torch.cumsum(route.indices.to(torch.int64), dim=-1)
    active = torch.arange(decoded.shape[-1], device=q.device).view(1, 1, 1, -1) < route.counts[..., None]
    if bool((active & (decoded >= math.ceil(seq / 32))).any().item()):
        raise RuntimeError("Experimental route contains an out-of-range key tile.")
    if bool((active[..., 1:] & (decoded[..., 1:] <= decoded[..., :-1])).any().item()):
        raise RuntimeError("Experimental route key indices are not strictly increasing.")
    out = native.block_sparse_int8_attention_from_prequantized(
        native.prequantize_int8_attention(q, k, v, cta_k=64),
        route, output_layout=native.OUTPUT_NHD, validate_geometry=False,
    )
    torch.cuda.synchronize()
    if not bool(torch.isfinite(out).all().item()):
        raise RuntimeError("Experimental sparse attention smoke test returned NaN/Inf.")
    del q, k, v, route, out
    torch.cuda.empty_cache()
    return {"passed": True, "backend": "experimental frame-aware INT8 sparse", "capability": list(cap)}
