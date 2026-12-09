"""REF2VA image-reference preprocessing and VAE encoding.

This module is deliberately separate from FL2VA keyframe conditioning:
references preserve their own aspect ratio and become independent packed
video-latent blocks. It does not perform transformer sampling.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .h3_native.vae import load_h3_video_vae


REFERENCE_SHORT_EDGE_CAP = 2048
REFERENCE_MULTIPLE = 32
REFERENCE_ENCODE_SEED = 42
REFERENCE_PATCH = (1, 2, 2)


def _nearest_multiple(value: float, multiple: int = REFERENCE_MULTIPLE) -> int:
    return max(multiple, int(round(float(value) / multiple)) * multiple)


def resolve_reference_image_size(
    width: int,
    height: int,
    *,
    short_edge_cap: int = REFERENCE_SHORT_EDGE_CAP,
) -> tuple[int, int]:
    """Official Ref2VA 'max' policy: preserve ratio, never upscale, cap short edge."""
    width, height = int(width), int(height)
    if width < 1 or height < 1:
        raise ValueError("Reference image dimensions must be positive.")
    if width > 4 * height or height > 4 * width:
        raise ValueError("Reference image aspect ratio must be between 1:4 and 4:1.")
    if short_edge_cap < REFERENCE_MULTIPLE:
        raise ValueError("Reference short-edge cap is too small.")
    scale = min(1.0, float(short_edge_cap) / min(width, height))
    return (
        _nearest_multiple(width * scale),
        _nearest_multiple(height * scale),
    )


def prepare_reference_image(image: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
    """RGB/LANCZOS resize to Ref2VA's independent reference canvas; never crop."""
    if not isinstance(image, Image.Image):
        raise TypeError("Reference must be a PIL image.")
    source = image.convert("RGB")
    source_width, source_height = source.size
    width, height = resolve_reference_image_size(source_width, source_height)
    if source.size != (width, height):
        source = source.resize((width, height), Image.Resampling.LANCZOS)
    return source, {
        "source_width": source_width,
        "source_height": source_height,
        "width": width,
        "height": height,
        "resize_policy": "max_short_edge_2048_no_upscale_nearest_32",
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
    def encode(self, image: Image.Image) -> tuple[torch.Tensor, dict[str, Any]]:
        if self.closed or self.model is None:
            raise RuntimeError("REF2VA image encoder is closed.")
        prepared, info = prepare_reference_image(image)
        width, height = prepared.size
        pixels = torch.from_numpy(np.asarray(prepared, dtype=np.uint8).copy())
        pixels = pixels.to(torch.float32).div_(255.0)
        pixels = pixels.movedim(-1, 0).unsqueeze(0).unsqueeze(2)
        device = torch.device("cuda:0")
        self.model.encoder.to(device=device, dtype=self.model.compute_dtype)
        self.model.quant_conv.to(device=device, dtype=self.model.compute_dtype)
        try:
            pixels = pixels.to(device=device, dtype=self.model.compute_dtype)
            pixels = ((pixels * 2.0 - 1.0 + 1.0) * 0.5 - self.model.pixel_mean.to(pixels)) / self.model.pixel_std.to(pixels)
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

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
