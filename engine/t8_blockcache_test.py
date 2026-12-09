"""Experimental T8-style residual block cache for the standalone H3 engine.

This module is installed only by test_t8_blockcache_app.py. It does not modify
or activate caching in the normal app/beta app processes.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class _ForwardState:
    engine: object
    cache: "T8ResidualCache"
    sigma: float
    block0_target: torch.Tensor | None = None
    hit: bool = False


class T8ResidualCache:
    """Per-generation CPU residual cache; never shared across prompts or seeds."""

    def __init__(self):
        self._lock = threading.RLock()
        self.reset()

    def reset(self, *, enabled=True, threshold=1.0, max_consecutive_hits=1):
        with self._lock:
            self.enabled = bool(enabled)
            self.threshold = float(threshold)
            self.max_consecutive_hits = int(max_consecutive_hits)
            self.start_sigma = 0.95
            self.end_sigma = 0.15
            self.metric_stride = 8
            self.previous_audio = None
            self.previous_video = None
            self.audio_tail = None
            self.video_tail = None
            self.tail_shape = None
            self.tail_dtype = None
            self.consecutive_hits = 0
            self.total_forwards = 0
            self.full_forwards = 0
            self.hits = 0
            self.skipped_blocks = 0
            self.last_audio_score = None
            self.last_video_score = None
            self.last_sigma = None
            self.last_decision = "waiting"
            self.last_forward_seconds = 0.0
            self.last_tail_mib = 0.0

    @staticmethod
    def _sample(value: torch.Tensor, stride: int) -> torch.Tensor:
        return value[::stride, ::stride].detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()

    @staticmethod
    def _relative_difference(previous: torch.Tensor, current: torch.Tensor) -> float:
        denominator = previous.abs().mean().clamp_min(1.0e-6)
        return float(((current - previous).abs().mean() / denominator).item())

    def _indicators(self, before, after, audio_start, audio_end, video_start, video_end):
        stride = self.metric_stride
        audio = self._sample(after[audio_start:audio_end], stride) - self._sample(
            before[audio_start:audio_end], stride
        )
        video = self._sample(after[video_start:video_end], stride) - self._sample(
            before[video_start:video_end], stride
        )
        return audio.contiguous(), video.contiguous()

    def evaluate_block0(
        self, before, after, *, sigma, audio_start, audio_end, video_start, video_end
    ):
        audio_indicator, video_indicator = self._indicators(
            before, after, audio_start, audio_end, video_start, video_end
        )
        with self._lock:
            self.last_sigma = float(sigma)
            self.last_audio_score = None
            self.last_video_score = None
            eligible = self.end_sigma < float(sigma) <= self.start_sigma
            can_compare = (
                self.audio_tail is not None
                and self.video_tail is not None
                and self.previous_audio is not None
                and self.previous_video is not None
            )
            if eligible and can_compare:
                audio_score = self._relative_difference(self.previous_audio, audio_indicator)
                video_score = self._relative_difference(self.previous_video, video_indicator)
                self.last_audio_score = audio_score
                self.last_video_score = video_score
                if (
                    max(audio_score, video_score) < self.threshold
                    and self.consecutive_hits < self.max_consecutive_hits
                ):
                    self.consecutive_hits += 1
                    self.hits += 1
                    self.skipped_blocks += 49
                    self.last_decision = "HIT"
                    return True, self.audio_tail, self.video_tail

            # A miss refreshes the indicator and forces a complete transformer pass.
            self.previous_audio = audio_indicator
            self.previous_video = video_indicator
            self.audio_tail = None
            self.video_tail = None
            self.tail_shape = None
            self.consecutive_hits = 0
            self.full_forwards += 1
            self.last_decision = "FULL"
            return False, None, None

    def store_tail(self, block0_target, final_target, audio_count):
        with self._lock:
            delta = (final_target - block0_target).detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous()
            self.audio_tail = delta[:audio_count].clone()
            self.video_tail = delta[audio_count:].clone()
            self.tail_shape = tuple(delta.shape)
            self.tail_dtype = str(final_target.dtype)
            self.last_tail_mib = (
                self.audio_tail.numel() * self.audio_tail.element_size()
                + self.video_tail.numel() * self.video_tail.element_size()
            ) / (1024.0 * 1024.0)

    def note_disabled_forward(self):
        with self._lock:
            self.total_forwards += 1
            self.full_forwards += 1
            self.last_decision = "DISABLED"

    def note_forward(self):
        with self._lock:
            self.total_forwards += 1

    def summary(self):
        with self._lock:
            return {
                "enabled": self.enabled,
                "threshold": self.threshold,
                "max_consecutive_hits": self.max_consecutive_hits,
                "total_forwards": self.total_forwards,
                "full_forwards": self.full_forwards,
                "hits": self.hits,
                "skipped_blocks": self.skipped_blocks,
                "last_audio_score": self.last_audio_score,
                "last_video_score": self.last_video_score,
                "last_sigma": self.last_sigma,
                "last_decision": self.last_decision,
                "cached_tail_mib": round(self.last_tail_mib, 2),
            }


class _BlockProxy(nn.Module):
    """Delegates real blocks; after a hit, blocks 1..49 become no-ops."""

    def __init__(self, inner, block_index, state):
        super().__init__()
        self.inner = inner
        self.block_index = int(block_index)
        self.state = state
        self._print_residual_diagnostics = False
        self._print_internal_diagnostics = False

    @property
    def device(self):
        if self.inner is None:
            return torch.device("cpu")
        return self.inner.device

    @property
    def lora(self):
        return None if self.inner is None else self.inner.lora

    @lora.setter
    def lora(self, value):
        if self.inner is not None:
            self.inner.lora = value

    @property
    def print_residual_diagnostics(self):
        return self._print_residual_diagnostics

    @print_residual_diagnostics.setter
    def print_residual_diagnostics(self, value):
        self._print_residual_diagnostics = bool(value)
        if self.inner is not None:
            self.inner.print_residual_diagnostics = bool(value)

    @property
    def print_internal_diagnostics(self):
        return self._print_internal_diagnostics

    @print_internal_diagnostics.setter
    def print_internal_diagnostics(self, value):
        self._print_internal_diagnostics = bool(value)
        if self.inner is not None:
            self.inner.print_internal_diagnostics = bool(value)

    def to(self, *args, **kwargs):
        if self.state.hit and self.block_index > 0:
            return self
        if self.inner is not None:
            self.inner.to(*args, **kwargs)
        return self

    def forward(self, hidden, modulation_table, adaln_indices, position_ids, inv_freq):
        if self.state.hit and self.block_index > 0:
            return hidden

        if self.inner is None:
            return hidden

        if self.block_index == 0:
            engine = self.state.engine
            layout = engine.layout
            audio_start, audio_end = layout["audio_start"], layout["audio_end"]
            video_start, video_end = layout["video_start"], layout["video_end"]
            before = hidden
            after = self.inner(
                hidden, modulation_table, adaln_indices, position_ids, inv_freq
            )
            hit, audio_tail, video_tail = self.state.cache.evaluate_block0(
                before,
                after,
                sigma=self.state.sigma,
                audio_start=audio_start,
                audio_end=audio_end,
                video_start=video_start,
                video_end=video_end,
            )
            if hit:
                after[audio_start:audio_end].add_(
                    audio_tail.to(device=after.device, dtype=after.dtype)
                )
                after[video_start:video_end].add_(
                    video_tail.to(device=after.device, dtype=after.dtype)
                )
                self.state.hit = True
                # Cached tails already include this generation's block LoRAs.
                # Avoid loading the remaining 49 adapters on a hit.
                engine.lora = None
                print(
                    "[T8] CACHE HIT · skipped transformer blocks 2–50 "
                    f"(audio={self.state.cache.last_audio_score:.4f}, "
                    f"video={self.state.cache.last_video_score:.4f})",
                    flush=True,
                )
            else:
                self.state.block0_target = after[
                    audio_start:video_end
                ].detach().to(device="cpu", dtype=torch.float32).clone()
            return after

        after = self.inner(
            hidden, modulation_table, adaln_indices, position_ids, inv_freq
        )
        if self.block_index == 49 and not self.state.hit:
            layout = self.state.engine.layout
            audio_count = layout["audio_count"]
            self.state.cache.store_tail(
                self.state.block0_target,
                after[layout["audio_start"]:layout["video_end"]],
                audio_count,
            )
        return after


_CACHE = T8ResidualCache()
_ORIGINAL_FORWARD = None


def install_t8_patch(engine_class):
    """Patch only the process importing this experimental test application."""
    global _ORIGINAL_FORWARD
    if _ORIGINAL_FORWARD is not None:
        return _CACHE
    _ORIGINAL_FORWARD = engine_class.forward

    def t8_forward(engine, *args, **kwargs):
        if not _CACHE.enabled:
            _CACHE.note_disabled_forward()
            return _ORIGINAL_FORWARD(engine, *args, **kwargs)

        sigma = kwargs.get("sigma_video")
        if sigma is None and len(args) >= 3:
            sigma = args[2]
        if sigma is None:
            raise RuntimeError("T8 test could not read the current video sigma.")

        _CACHE.note_forward()
        state = _ForwardState(engine=engine, cache=_CACHE, sigma=float(sigma))
        original_blocks = engine.transformer_blocks
        original_lora = engine.lora
        engine.transformer_blocks = nn.ModuleList([
            _BlockProxy(block, index, state)
            for index, block in enumerate(original_blocks)
        ])
        started = time.perf_counter()
        try:
            result = _ORIGINAL_FORWARD(engine, *args, **kwargs)
            if state.hit:
                print("[T8] This evaluation skipped 49/50 transformer blocks.", flush=True)
            return result
        finally:
            engine.transformer_blocks = original_blocks
            engine.lora = original_lora
            _CACHE.last_forward_seconds = time.perf_counter() - started

    engine_class.forward = t8_forward
    return _CACHE


def get_t8_cache():
    return _CACHE
