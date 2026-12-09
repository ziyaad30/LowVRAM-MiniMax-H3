# SPDX-License-Identifier: Apache-2.0
"""Window planning and synchronized AV latent stitching for MiniMax H3 continuation.

A continuation window repeats a clean video/audio latent overlap as conditioning.
Only the newly generated suffix is appended, so the cumulative latent timeline
contains no duplicated frames or audio tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def video_latent_frames(pixel_frames: int) -> int:
    """H3 temporal VAE latent length for a pixel-frame count on the 17n+5 grid."""
    if isinstance(pixel_frames, bool) or not isinstance(pixel_frames, int):
        raise TypeError("pixel_frames must be an integer")
    if pixel_frames < 5 or (pixel_frames - 5) % 17:
        raise ValueError("H3 video frame counts must satisfy 17*n + 5")
    return (pixel_frames - 5) // 17 * 5 + 2


def audio_latent_frames(pixel_frames: int) -> int:
    """H3 40-Hz audio latent boundary corresponding to a 24-FPS frame boundary."""
    if isinstance(pixel_frames, bool) or not isinstance(pixel_frames, int) or pixel_frames < 0:
        raise ValueError("pixel_frames must be a non-negative integer")
    return round(pixel_frames * 5 / 3)


@dataclass(frozen=True)
class ContinuationWindow:
    start: int
    end: int
    overlap: int

    @property
    def audio_start(self) -> int:
        return audio_latent_frames(self.start)

    @property
    def audio_end(self) -> int:
        return audio_latent_frames(self.end)

    @property
    def overlap_video_latents(self) -> int:
        return video_latent_frames(self.overlap) if self.overlap else 0

    @property
    def overlap_audio_latents(self) -> int:
        return audio_latent_frames(self.start + self.overlap) - self.audio_start


def plan_continuation_windows(
    total_frames: int,
    window_frames: int,
    overlap_frames: int,
    *,
    first_overlap: int = 0,
    origin: int = 0,
) -> list[ContinuationWindow]:
    """Plan overlapping windows on H3's temporal frame grid.

    total_frames includes the hidden initial overlap when first_overlap is set.
    origin is the source clip's global frame offset, used for temporal RoPE.
    """
    video_latent_frames(total_frames)
    video_latent_frames(window_frames)
    video_latent_frames(overlap_frames)
    if overlap_frames >= window_frames:
        raise ValueError("overlap_frames must be smaller than window_frames")
    if first_overlap and (
        first_overlap < 5
        or (first_overlap - 5) % 17
        or first_overlap >= min(total_frames, window_frames)
    ):
        raise ValueError("first_overlap must satisfy 17*n+5 and leave new frames in the first window")
    if isinstance(origin, bool) or not isinstance(origin, int) or origin < 0:
        raise ValueError("origin must be a non-negative integer")

    end = min(total_frames, window_frames)
    windows = [ContinuationWindow(origin, origin + end, first_overlap)]
    while end < total_frames:
        start = end - overlap_frames
        end = min(total_frames, start + window_frames)
        windows.append(ContinuationWindow(origin + start, origin + end, overlap_frames))
    return windows


def append_window_latents(
    accumulated_video: torch.Tensor | None,
    accumulated_audio: torch.Tensor | None,
    sampled_video: torch.Tensor,
    sampled_audio: torch.Tensor,
    *,
    overlap_frames: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append only a window's non-overlapping suffix to the cumulative AV latents.

    Video layout is [1,24,T,H,W]; audio layout is [1,32,2,T].
    When accumulated latents are None, the first window is returned unchanged.
    """
    if sampled_video.ndim != 5 or sampled_video.shape[:2] != (1, 24):
        raise ValueError(f"Expected sampled video [1,24,T,H,W], got {tuple(sampled_video.shape)}")
    if sampled_audio.ndim != 4 or tuple(sampled_audio.shape[:3]) != (1, 32, 2):
        raise ValueError(f"Expected sampled audio [1,32,2,T], got {tuple(sampled_audio.shape)}")
    if (accumulated_video is None) != (accumulated_audio is None):
        raise ValueError("Accumulated video and audio latents must be supplied together")
    if accumulated_video is None:
        if overlap_frames:
            raise ValueError("A non-zero first-window overlap requires an accumulated latent prefix")
        return sampled_video.contiguous(), sampled_audio.contiguous()

    if accumulated_video.ndim != 5 or accumulated_video.shape[:2] != (1, 24):
        raise ValueError("Accumulated video must have shape [1,24,T,H,W]")
    if accumulated_audio.ndim != 4 or tuple(accumulated_audio.shape[:3]) != (1, 32, 2):
        raise ValueError("Accumulated audio must have shape [1,32,2,T]")
    if tuple(accumulated_video.shape[-2:]) != tuple(sampled_video.shape[-2:]):
        raise ValueError("Continuation video latent canvas changed between windows")

    video_overlap = video_latent_frames(overlap_frames) if overlap_frames else 0
    audio_overlap = audio_latent_frames(overlap_frames) if overlap_frames else 0
    if video_overlap >= sampled_video.shape[2] or audio_overlap >= sampled_audio.shape[-1]:
        raise ValueError("Continuation overlap consumes the complete sampled window")
    if video_overlap > accumulated_video.shape[2] or audio_overlap > accumulated_audio.shape[-1]:
        raise ValueError("Continuation overlap exceeds the accumulated latent history")

    video_suffix = sampled_video[:, :, video_overlap:]
    audio_suffix = sampled_audio[:, :, :, audio_overlap:]
    if video_suffix.shape[2] == 0 or audio_suffix.shape[-1] == 0:
        raise ValueError("Continuation window produced an empty AV suffix")
    return (
        torch.cat((accumulated_video, video_suffix), dim=2).contiguous(),
        torch.cat((accumulated_audio, audio_suffix), dim=-1).contiguous(),
    )
