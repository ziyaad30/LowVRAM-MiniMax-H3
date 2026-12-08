"""Standalone streaming LightVAE-Lite video decoder for MiniMax H3."""
from __future__ import annotations

import gc
import types
from pathlib import Path

import torch

from .lightvae.h3_lightvae_decoder import Decoder
from .lightvae.utils import h3_decoded_frames
from .memory import cuda_memory_snapshot, host_memory_snapshot


DTYPE = torch.float16


def _streaming_decoder_forward(self, hidden_states):
    batch, channels, frames, height, width = hidden_states.shape
    hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(
        batch, frames * height * width, channels
    )

    device = self._h3_device
    self.proj_in.to(device=device, dtype=DTYPE)
    try:
        hidden_states = self.proj_in(hidden_states.to(device=device, dtype=DTYPE))
    finally:
        self.proj_in.to(device="cpu")

    num_patches = hidden_states.shape[1]
    register_tokens = self.register_tokens.to(
        device=device, dtype=DTYPE
    ).expand(batch, -1, -1)
    cls_token = torch.zeros_like(hidden_states[:, :1, :])
    hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)
    del register_tokens, cls_token

    grids = [
        2.0 * (
            torch.arange(0.5, size, dtype=torch.float32, device=device) / size
        ) - 1.0
        for size in (frames, height, width)
    ]
    position_ids = torch.stack(
        torch.meshgrid(*grids, indexing="ij"), dim=-1
    ).flatten(0, 2)
    position_ids = position_ids.unsqueeze(0).expand(batch, -1, -1)
    suffix_ids = position_ids.new_zeros(
        (batch, self.num_register_tokens + 1, 3)
    )
    position_ids = torch.cat([position_ids, suffix_ids], dim=1)
    self.rope.to(device=device)
    try:
        rotary_emb = self.rope(position_ids)
    finally:
        self.rope.to(device="cpu")
    del grids, position_ids, suffix_ids

    for index, block in enumerate(self.transformer_blocks):
        print(
            f"\r[H3 LightVAE] Decoder block {index + 1}/{len(self.transformer_blocks)}",
            end="", flush=True,
        )
        block.to(device=device, dtype=DTYPE)
        try:
            block.norm1.to(device=device, dtype=torch.float32)
            block.norm2.to(device=device, dtype=torch.float32)
            hidden_states = block(hidden_states, rotary_emb)
        finally:
            block.to(device="cpu")
    print(flush=True)
    del rotary_emb

    self.norm_out.to(device=device, dtype=DTYPE)
    try:
        hidden_states = self.norm_out(hidden_states)
    finally:
        self.norm_out.to(device="cpu")

    self.proj_out.to(device=device, dtype=DTYPE)
    try:
        hidden_states = self.proj_out(hidden_states)
    finally:
        self.proj_out.to(device="cpu")

    hidden_states = hidden_states[:, :num_patches, :]
    patch_size = self.patch_size
    patch_size_t = self.patch_size_t
    hidden_states = hidden_states.view(
        batch, frames, height, width, self.out_channels,
        patch_size_t, patch_size, patch_size,
    )
    hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return hidden_states.reshape(
        batch, self.out_channels, frames * patch_size_t,
        height * patch_size, width * patch_size,
    )


def _streaming_decode_clip(self, latents):
    mean = self.latents_mean.float().view(1, -1, 1, 1, 1)
    std = self.latents_std.float().view(1, -1, 1, 1, 1)
    latents = (latents.float() * std + mean).to(
        device=self._h3_device, dtype=DTYPE
    )
    self.post_quant_conv.to(device=self._h3_device, dtype=DTYPE)
    try:
        latents = self.post_quant_conv(latents)
    finally:
        self.post_quant_conv.to(device="cpu")
    return self.decoder(latents)


class H3VideoDecoder:
    """CPU-resident LightVAE-Lite weights with one decoder block on CUDA at a time."""

    def __init__(self, checkpoint: str | Path):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 LightVAE-Lite decoding requires CUDA.")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"LightVAE decoder checkpoint not found: {self.checkpoint}")
        if self.checkpoint.name.lower() != "lightvae-lite-h3-decoder.safetensors":
            raise ValueError("Unexpected H3 LightVAE decoder checkpoint filename.")

        print(f"[H3 LightVAE] Loading decoder: {self.checkpoint}", flush=True)
        self.model = Decoder(checkpoint=self.checkpoint)
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.to(device="cpu", dtype=DTYPE)
        self.model.decoder.rope.materialize_buffer("cpu")
        self.model.decoder._h3_device = torch.device("cuda:0")
        self.model.decoder.forward = types.MethodType(
            _streaming_decoder_forward, self.model.decoder
        )
        self.model._h3_device = torch.device("cuda:0")
        self.model._decode_clip = types.MethodType(_streaming_decode_clip, self.model)
        self._closed = False
        self.last_cuda_memory = {"available": False}
        self.last_host_memory = {"available": False}
        print(
            "[H3 LightVAE] Ready; decoder weights remain CPU-resident, "
            f"{len(self.model.decoder.transformer_blocks)} decoder blocks.",
            flush=True,
        )

    @torch.inference_mode()
    def decode(self, video_latent: torch.Tensor) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("H3 video decoder is closed.")
        if video_latent.ndim != 5 or video_latent.shape[0] != 1 or video_latent.shape[1] != 24:
            raise ValueError(
                f"Expected video latent [1,24,T,H,W], got {tuple(video_latent.shape)}"
            )
        if not bool(torch.isfinite(video_latent).all().item()):
            raise ValueError("Video latent contains NaN or Inf.")
        expected_frames = h3_decoded_frames(int(video_latent.shape[2]))
        latent_cpu = video_latent.detach().to(device="cpu", dtype=torch.float32)
        print(
            f"[H3 LightVAE] Decoding {tuple(video_latent.shape)} to {expected_frames} frames.",
            flush=True,
        )
        cuda_memory_snapshot(reset_peak=True)
        video = self.model(latent_cpu)
        torch.cuda.synchronize()
        self.last_cuda_memory = cuda_memory_snapshot()
        self.last_host_memory = host_memory_snapshot()
        expected = (
            1, 3, expected_frames,
            int(video_latent.shape[-2]) * 16,
            int(video_latent.shape[-1]) * 16,
        )
        if tuple(video.shape) != expected:
            raise RuntimeError(f"Unexpected LightVAE output {tuple(video.shape)}; expected {expected}.")
        if not bool(torch.isfinite(video).all().item()):
            raise RuntimeError("Decoded video contains NaN or Inf.")
        frames = (
            (video[0].detach().float() + 1.0)
            .mul_(0.5).clamp_(0.0, 1.0)
            .permute(1, 2, 3, 0).contiguous().cpu()
        )
        del latent_cpu, video
        gc.collect()
        torch.cuda.empty_cache()
        return frames

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
