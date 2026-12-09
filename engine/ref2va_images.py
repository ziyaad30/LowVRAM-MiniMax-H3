"""REF2VA image-reference preprocessing and VAE encoding.

This module is deliberately separate from FL2VA keyframe conditioning:
references preserve their own aspect ratio and become independent packed
video-latent blocks. It does not perform transformer sampling.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .h3_native.vae import load_h3_video_vae


REFERENCE_MULTIPLE = 32
REFERENCE_ENCODE_SEED = 42
REFERENCE_PATCH = (1, 2, 2)


def resolve_reference_image_size(
    width: int,
    height: int,
    *,
    long_edge_cap: int,
) -> tuple[int, int]:
    """Resize within a long-edge budget while preserving each reference's ratio.

    Dimensions are selected in 32-pixel VAE-compatible increments. The
    closest achievable aspect ratio wins; ties use the largest pixel area.
    The image is never upscaled and is never cropped or padded.
    """
    width, height = int(width), int(height)
    if width < REFERENCE_MULTIPLE or height < REFERENCE_MULTIPLE:
        raise ValueError("Reference image width and height must each be at least 32 pixels.")
    if width > 4 * height or height > 4 * width:
        raise ValueError("Reference image aspect ratio must be between 1:4 and 4:1.")
    if long_edge_cap < REFERENCE_MULTIPLE:
        raise ValueError("Reference long-edge cap is too small.")

    scale = min(1.0, float(long_edge_cap) / max(width, height))
    max_width = max(REFERENCE_MULTIPLE, (int(width * scale) // REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)
    max_height = max(REFERENCE_MULTIPLE, (int(height * scale) // REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)
    target_ratio = float(width) / float(height)

    best_size = None
    best_score = None
    for candidate_width in range(REFERENCE_MULTIPLE, max_width + 1, REFERENCE_MULTIPLE):
        for candidate_height in range(REFERENCE_MULTIPLE, max_height + 1, REFERENCE_MULTIPLE):
            ratio_error = abs((candidate_width / candidate_height) / target_ratio - 1.0)
            area = candidate_width * candidate_height
            score = (ratio_error, -area)
            if best_score is None or score < best_score:
                best_score = score
                best_size = (candidate_width, candidate_height)

    if best_size is None:
        raise ValueError("Reference image is too small for the H3 VAE's 32-pixel alignment.")
    return best_size


def prepare_reference_image(
    image: Image.Image,
    *,
    output_width: int = 512,
    output_height: int = 512,
) -> tuple[Image.Image, dict[str, Any]]:
    """Use Magic Kernel Sharp on an independent REF2VA reference canvas.

    Unlike FL2VA target-frame preprocessing, REF2VA references must not be
    resized-to-cover or center-cropped: each image retains its own aspect ratio.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("Reference must be a PIL image.")
    import scalerack

    source = image.convert("RGB")
    source_width, source_height = source.size
    output_width, output_height = int(output_width), int(output_height)
    if output_width < REFERENCE_MULTIPLE or output_height < REFERENCE_MULTIPLE:
        raise ValueError("Output video dimensions must each be at least 32 pixels.")
    long_edge_cap = max(output_width, output_height)
    width, height = resolve_reference_image_size(
        source_width, source_height, long_edge_cap=long_edge_cap
    )
    if source.size != (width, height):
        source = scalerack.magic_kernel_sharp(
            source, width=width, height=height, version=2021
        )
    return source, {
        "source_width": source_width,
        "source_height": source_height,
        "width": width,
        "height": height,
        "resize_policy": "magic_kernel_sharp_v2021_output_long_edge_ratio_preserving_32_aligned_no_crop",
        "max_long_edge": long_edge_cap,
        "output_width": output_width,
        "output_height": output_height,
        "source_aspect_ratio": source_width / source_height,
        "prepared_aspect_ratio": width / height,
        "resize_kernel": "scalerack_magic_kernel_sharp",
        "resize_version": 2021,
        "cropped": False,
    }


def patchify_reference_latent(
    latent: torch.Tensor,
    patch_size: tuple[int, int, int] = REFERENCE_PATCH,
) -> torch.Tensor:
    """Pack one [1,24,1,H,W] reference latent into H3's [rows,96] video tokens."""
    if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != 24:
        raise ValueError(f"Expected one [1,24,T,H,W] latent, got {tuple(latent.shape)}.")
    pt, ph, pw = (int(v) for v in patch_size)
    _, channels, frames, height, width = latent.shape
    if frames % pt or height % ph or width % pw:
        raise ValueError("Reference latent dimensions must be divisible by the transformer patch.")
    rows = latent.reshape(
        1, channels, frames // pt, pt, height // ph, ph, width // pw, pw
    ).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return rows.reshape(-1, channels * pt * ph * pw).contiguous()



def _spatial_axis(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    values = np.linspace(left, left + ratio, dim // patch, endpoint=False) * 32.0
    return torch.from_numpy(values).to(torch.float64)


def _reference_frame_grid(
    latent_height: int, latent_width: int, patch_h: int, patch_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    sqrt_area = float(np.sqrt(latent_height * latent_width))
    h_axis = _spatial_axis(latent_height, patch_h, sqrt_area)
    w_axis = _spatial_axis(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(h_axis, w_axis, indexing="ij")
    return torch.stack([item.reshape(-1) for item in grids], dim=-1), w_axis


def _target_temporal_grid(num_frames: int, origin: float) -> torch.Tensor:
    pattern = (1, 4, 4, 4, 4)
    spans = torch.tensor(
        [(5.0 / 3.0) * pattern[index % len(pattern)] for index in range(num_frames)],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def build_ref2va_image_layout(
    text_token_tags: torch.Tensor,
    reference_latent_shapes: list[tuple[int, ...]],
    *,
    target_latent_frames: int,
    target_latent_height: int,
    target_latent_width: int,
    target_audio_latents: int,
    patch_size: tuple[int, int, int] = REFERENCE_PATCH,
    audio_channels: int = 2,
    audio_tag: int = 2,
    video_tag: int = 0,
) -> dict[str, torch.Tensor | int | list[tuple[int, int]]]:
    """Build the image-only REF2VA layout: text, image refs, target audio, target video.

    text_token_tags must already include Qwen3-VL vision-block rows tagged
    as video. Returned tensors are CPU-resident; position_ids are fp64.
    """
    if text_token_tags.ndim != 1 or text_token_tags.numel() < 1:
        raise ValueError("Qwen text_token_tags must be a non-empty 1-D tensor.")
    if len(reference_latent_shapes) < 1 or len(reference_latent_shapes) > 9:
        raise ValueError("REF2VA requires between 1 and 9 image-reference latents.")
    pt, ph, pw = (int(value) for value in patch_size)
    if (pt, ph, pw) != REFERENCE_PATCH:
        raise ValueError(f"REF2VA checkpoint patch size must be {REFERENCE_PATCH}.")
    if min(target_latent_frames, target_latent_height, target_latent_width, target_audio_latents) < 1:
        raise ValueError("Target latent dimensions and audio length must be positive.")
    if target_latent_frames % pt or target_latent_height % ph or target_latent_width % pw:
        raise ValueError("Target latent dimensions must be divisible by the transformer patch.")
    if audio_channels != 2:
        raise ValueError("MiniMax H3 audio uses two channel rows.")

    text_count = int(text_token_tags.numel())
    reference_geometries = []
    reference_row_counts = []
    for shape in reference_latent_shapes:
        if len(shape) != 5 or int(shape[0]) != 1 or int(shape[1]) != 24:
            raise ValueError(f"Invalid REF2VA image latent shape: {shape}")
        frames, height, width = (int(v) for v in shape[2:5])
        if frames != 1 or height % ph or width % pw:
            raise ValueError(f"Image-reference latent is not patch-aligned: {shape}")
        rows = frames * (height // ph) * (width // pw)
        reference_geometries.append((frames, height, width))
        reference_row_counts.append(rows)

    target_rows_per_frame = (target_latent_height // ph) * (target_latent_width // pw)
    reference_rows = sum(reference_row_counts)
    target_video_rows = target_latent_frames * target_rows_per_frame
    target_audio_rows = target_audio_latents * audio_channels
    sequence_length = text_count + reference_rows + target_audio_rows + target_video_rows

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:text_count, 0] = torch.arange(text_count, dtype=torch.float64)
    video_indices_parts = []
    cursor = text_count
    rotary_time = float(text_count)
    reference_segments = []
    for (frames, height, width), row_count in zip(reference_geometries, reference_row_counts):
        start, end = cursor, cursor + row_count
        frame_grid, _ = _reference_frame_grid(height, width, ph, pw)
        position_ids[start:end, 0] = rotary_time
        position_ids[start:end, 1:] = frame_grid
        video_indices_parts.append(torch.arange(start, end, dtype=torch.long))
        reference_segments.append((start, end))
        cursor = end
        rotary_time += 1.0

    audio_start = cursor
    audio_end = audio_start + target_audio_rows
    video_start = audio_end
    video_end = video_start + target_video_rows
    if video_end != sequence_length:
        raise RuntimeError("REF2VA packed sequence length mismatch.")

    target_frame_grid, target_width_grid = _reference_frame_grid(
        target_latent_height, target_latent_width, ph, pw
    )
    audio_time = rotary_time + torch.arange(target_audio_latents, dtype=torch.float64)
    position_ids[audio_start:audio_end, 0] = audio_time.repeat(audio_channels)
    position_ids[audio_start:audio_end, 2] = torch.cat([
        torch.full((target_audio_latents,), float(target_width_grid[0]), dtype=torch.float64),
        torch.full((target_audio_latents,), float(target_width_grid[-1]), dtype=torch.float64),
    ])

    video_times = _target_temporal_grid(target_latent_frames, rotary_time)
    video_positions = torch.empty(target_latent_frames, target_rows_per_frame, 3, dtype=torch.float64)
    video_positions[:, :, 0] = video_times[:, None]
    video_positions[:, :, 1:] = target_frame_grid[None]
    position_ids[video_start:video_end] = video_positions.reshape(-1, 3)

    video_indices_parts.append(torch.arange(video_start, video_end, dtype=torch.long))
    video_indices = torch.cat(video_indices_parts)
    audio_indices = torch.arange(audio_start, audio_end, dtype=torch.long)
    text_indices = torch.arange(text_count, dtype=torch.long)
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[text_indices] = text_token_tags.to(torch.long)
    token_tags[audio_indices] = int(audio_tag)
    token_tags[video_indices] = int(video_tag)

    return {
        "position_ids": position_ids,
        "token_tags": token_tags,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
        "num_condition_video_rows": reference_rows,
        "num_condition_audio_rows": 0,
        "reference_segments": reference_segments,
        "audio_segment": (audio_start, audio_end),
        "target_video_segment": (video_start, video_end),
        "sequence_length": sequence_length,
    }


class Ref2VAImageEncoder:
    """Tiled, low-VRAM H3 VAE encoder for independent REF2VA image references."""

    def __init__(self, checkpoint: str | Path):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"H3 video VAE not found: {self.checkpoint}")
        if not torch.cuda.is_available():
            raise RuntimeError("REF2VA image VAE encoding requires CUDA.")
        self.model = load_h3_video_vae(
            str(self.checkpoint),
            device="cpu",
            dtype=torch.float16,
            skip_prefixes=("decoder.",),
            include_prefixes=("encoder.", "quant_conv."),
        )
        self.closed = False

    @torch.inference_mode()
    def encode_prepared(self, prepared: Image.Image) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode an already-prepared image without resizing it a second time."""
        if self.closed or self.model is None:
            raise RuntimeError("REF2VA image encoder is closed.")
        if not isinstance(prepared, Image.Image) or prepared.mode != "RGB":
            raise TypeError("encode_prepared expects the shared RGB prepared image.")
        width, height = prepared.size
        info = {
            "width": width,
            "height": height,
            "resize_policy": "prepared_once_scalerack_magic_kernel_sharp_v2021",
            "resize_kernel": "scalerack_magic_kernel_sharp",
            "resize_version": 2021,
            "cropped": False,
        }
        pixels = torch.from_numpy(np.asarray(prepared, dtype=np.uint8).copy())
        pixels = pixels.to(torch.float32).div_(255.0)
        pixels = pixels.movedim(-1, 0).unsqueeze(0).unsqueeze(2)
        device = torch.device("cuda:0")
        self.model.encoder.to(device=device, dtype=torch.float16)
        self.model.quant_conv.to(device=device, dtype=torch.float16)
        try:
            pixels = pixels.to(device=device, dtype=torch.float16)
            pixels = (pixels - self.model.pixel_mean.to(pixels)) / self.model.pixel_std.to(pixels)
            moments = self.model._encode(pixels).float()[:, :, -1:]
            mean, logvar = moments.chunk(2, dim=1)
            logvar = logvar.clamp(-30.0, 20.0)
            generator = torch.Generator(device="cpu").manual_seed(REFERENCE_ENCODE_SEED)
            noise = torch.randn(mean.shape, generator=generator, device="cpu", dtype=torch.float32).to(
                device=device, dtype=mean.dtype
            )
            posterior_sample = mean + torch.exp(0.5 * logvar) * noise
            posterior_sample = posterior_sample.to(torch.float16).float()
            latent = (posterior_sample - self.model.latents_mean.to(posterior_sample)) / self.model.latents_std.to(posterior_sample)
            latent = latent.detach().to(device="cpu", dtype=torch.float32).contiguous()
        finally:
            self.model.encoder.to("cpu")
            self.model.quant_conv.to("cpu")
            del pixels
            gc.collect()
            torch.cuda.empty_cache()

        expected = (1, 24, 1, height // 16, width // 16)
        if tuple(latent.shape) != expected:
            raise RuntimeError(f"REF2VA image latent shape {tuple(latent.shape)}; expected {expected}.")
        if not bool(torch.isfinite(latent).all().item()):
            raise RuntimeError("REF2VA image latent contains NaN or Inf.")
        rows = patchify_reference_latent(latent)
        info.update({
            "latent_shape": list(latent.shape),
            "packed_video_rows": int(rows.shape[0]),
            "packed_row_width": int(rows.shape[1]),
            "encode_seed": REFERENCE_ENCODE_SEED,
        })
        del rows, moments, mean, logvar, noise, posterior_sample
        return latent, info

    @torch.inference_mode()
    def encode(
        self,
        image: Image.Image,
        *,
        output_width: int = 512,
        output_height: int = 512,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compatibility wrapper: prepare once, then encode the same pixels."""
        prepared, info = prepare_reference_image(
            image, output_width=output_width, output_height=output_height
        )
        latent, encoded_info = self.encode_prepared(prepared)
        info.update(encoded_info)
        return latent, info

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
