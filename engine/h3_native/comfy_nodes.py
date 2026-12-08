"""Standalone ports of ComfyUI's default VAE Encode and VAE Decode nodes.

Node behaviour is copied from ComfyUI/nodes.py (VAEEncode.encode and
VAEDecode.decode). The adapter supplies the minimal VAE interface without
ComfyUI imports, model patchers, or the tiled-node fallback.
"""
from __future__ import annotations
import torch


class StandaloneComfyVAE:
    """Minimal standalone equivalent of the ComfyUI H3 VAE wrapper boundary."""

    def __init__(self, model):
        self.model = model

    def encode(self, pixel_samples: torch.Tensor) -> torch.Tensor:
        # ComfyUI VAE.encode: BHWC [0,1] -> BCTHW [-1,1] for a video VAE.
        if pixel_samples.ndim != 4 or pixel_samples.shape[-1] not in (3, 4):
            raise ValueError(f"VAE Encode expects BHWC images, got {tuple(pixel_samples.shape)}")
        pixels = pixel_samples[..., :3].movedim(-1, 1)
        pixels = pixels.movedim(1, 0).unsqueeze(0).mul(2.0).sub(1.0)
        return self.model.encode_pixels_to_latents(pixels)

    def decode(self, samples: torch.Tensor) -> torch.Tensor:
        # ComfyUI VAE.decode returns BHWC/BTHWC pixels in [0,1].
        if samples.ndim != 5:
            raise ValueError(f"VAE Decode expects BCTHW latents, got {tuple(samples.shape)}")
        pixels = self.model.decode_to_pixels(samples)
        return pixels.add(1.0).mul_(0.5).clamp_(0.0, 1.0).movedim(1, -1)


class VAEEncode:
    """ComfyUI nodes.py default VAE Encode node."""

    def encode(self, vae, pixels):
        t = vae.encode(pixels)
        return ({"samples": t},)


class VAEDecode:
    """ComfyUI nodes.py default VAE Decode node."""

    def decode(self, vae, samples):
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        images = vae.decode(latent)
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)
