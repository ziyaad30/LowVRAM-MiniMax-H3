"""Standalone low-VRAM MiniMax H3 INT8 ConvRot video decoder."""
from __future__ import annotations
import gc
import os
import types
from pathlib import Path
import torch
from safetensors import safe_open
from .h3_native.vae import load_h3_video_vae, token_ids, unpatch_rows
from .h3_native.loader import load_module_from_safetensors
from .memory import cuda_memory_snapshot, host_memory_snapshot

DTYPE = torch.float16

# Release cached CUDA allocations periodically while streaming decoder blocks.
# Set H3_VAE_CLEANUP_EVERY_BLOCKS=0 to disable periodic cleanup.
def _cleanup_interval() -> int:
    raw = os.environ.get("H3_VAE_CLEANUP_EVERY_BLOCKS", "4")
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("H3_VAE_CLEANUP_EVERY_BLOCKS must be a non-negative integer.") from exc
    if value < 0:
        raise ValueError("H3_VAE_CLEANUP_EVERY_BLOCKS must be a non-negative integer.")
    return value


def _release_cuda_cache() -> tuple[float, float]:
    """Collect unreachable temporaries and return unused CUDA allocator blocks."""
    gc.collect()
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    return allocated, reserved

def _streaming_decoder_forward(self, x):
    batch, _, frames, height, width = x.shape
    device = torch.device("cuda:0")
    x = x.to(device=device, dtype=DTYPE)
    self.x_embedder.to(device=device)
    try:
        hidden = self.x_embedder(x.flatten(2).transpose(1, 2))
    finally:
        self.x_embedder.to(device="cpu")
    num_patches = hidden.shape[1]
    registers = self.register_tokens.to(device=device, dtype=hidden.dtype).expand(batch, -1, -1)
    hidden = torch.cat([hidden, registers, torch.zeros_like(hidden[:, :1, :])], dim=1)
    del registers

    self.pos_embed.to(device=device)
    try:
        ids = token_ids((frames, height, width), device, torch.float32)
        suffix = torch.zeros(1 + self.num_register_tokens, 3, device=device, dtype=ids.dtype)
        rope = self.pos_embed(torch.cat([ids, suffix], dim=0))
    finally:
        self.pos_embed.to(device="cpu")
    del ids, suffix

    total = len(self.transformer_blocks)
    cleanup_every = _cleanup_interval()
    for index, block in enumerate(self.transformer_blocks):
        prefix = f"decoder.transformer_blocks.{index}."
        load_module_from_safetensors(
            self, self._h3_checkpoint_path, prefix, block, dtype=DTYPE
        )
        block.to(device=device)
        try:
            hidden = block(hidden, rope)
        finally:
            # Drop this block's host and device weights. The next iteration
            # reloads only its own tensors from the checkpoint.
            block.to(device="meta")
            gc.collect()
        completed = index + 1
        if cleanup_every and (completed % cleanup_every == 0 or completed == total):
            allocated, reserved = _release_cuda_cache()
            print(
                f"\r[H3 VAE] Blocks {completed}/{total} | "
                f"CUDA {allocated:.0f} MB allocated / {reserved:.0f} MB reserved",
                end="",
                flush=True,
            )
        elif completed % 4 == 0 or completed == total:
            print(f"\r[H3 VAE] Decoder blocks {completed}/{total}", end="", flush=True)
    print(flush=True)
    del rope

    self.norm_out.to(device=device)
    try:
        hidden = self.norm_out(hidden)
    finally:
        self.norm_out.to(device="cpu")
    self.proj_out.to(device=device)
    try:
        rows = self.proj_out(hidden)[:, :num_patches]
    finally:
        self.proj_out.to(device="cpu")
    del hidden
    return unpatch_rows(rows, frames, height, width, self.out_channels,
                        self.patch_size_t, self.patch_size)

def _streaming_decode_pixels(self, z):
    device = torch.device("cuda:0")
    self.post_quant_conv.to(device=device)
    try:
        z = self.post_quant_conv(z.to(device=device, dtype=DTYPE))
    finally:
        self.post_quant_conv.to(device="cpu")
    return self.decoder(z)

class H3VideoDecoder:
    """Disk-backed H3 VAE; only the active transformer block is resident."""
    def __init__(self, checkpoint: str | Path):
        if not torch.cuda.is_available():
            raise RuntimeError("H3 video VAE decoding requires CUDA.")
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"H3 video VAE checkpoint not found: {self.checkpoint}")
        print(f"[H3 VAE] Loading INT8 ConvRot decoder: {self.checkpoint}", flush=True)
        self.model = load_h3_video_vae(
            str(self.checkpoint), device="cpu", dtype=DTYPE,
            skip_prefixes=("decoder.transformer_blocks.",),
        )
        self.model._h3_checkpoint_path = str(self.checkpoint)
        self.model.decoder.forward = types.MethodType(_streaming_decoder_forward, self.model.decoder)
        self.model._decode_pixels = types.MethodType(_streaming_decode_pixels, self.model)
        self._closed = False
        self.last_cuda_memory = {"available": False}
        self.last_host_memory = {"available": False}
        print(
            f"[H3 VAE] Ready; {len(self.model.decoder.transformer_blocks)} transformer "
            "blocks will be loaded from disk one at a time.",
            flush=True,
        )

    @torch.inference_mode()
    def decode(self, video_latent: torch.Tensor) -> torch.Tensor:
        if self._closed: raise RuntimeError("H3 video decoder is closed.")
        if video_latent.ndim != 5 or video_latent.shape[0] != 1 or video_latent.shape[1] != 24:
            raise ValueError(f"Expected video latent [1,24,T,H,W], got {tuple(video_latent.shape)}")
        if not bool(torch.isfinite(video_latent).all().item()):
            raise ValueError("Video latent contains NaN or Inf.")
        expected = self.model.decode_output_shape(tuple(video_latent.shape))
        latent_cpu = video_latent.detach().to(device="cpu", dtype=torch.float32)
        cuda_memory_snapshot(reset_peak=True)
        frames = []
        for decoded in self.model.decode_to_pixel_frames(latent_cpu):
            chunk = decoded[0].detach().to(device="cpu", dtype=torch.float32)
            chunk = ((chunk.permute(1, 2, 3, 0) + 1.0) * 0.5).clamp_(0.0, 1.0)
            frames.append(chunk)
            del chunk, decoded
        torch.cuda.synchronize()
        video = torch.cat(frames, dim=0)
        self.last_cuda_memory = cuda_memory_snapshot()
        self.last_host_memory = host_memory_snapshot()
        wanted = (expected[2], expected[3], expected[4], 3)
        if tuple(video.shape) != wanted:
            raise RuntimeError(f"Unexpected H3 VAE output {tuple(video.shape)}; expected {wanted}.")
        if not bool(torch.isfinite(video).all().item()):
            raise RuntimeError("Decoded H3 video contains NaN or Inf.")
        del latent_cpu, frames
        gc.collect()
        torch.cuda.empty_cache()
        return video

    def close(self):
        if self._closed: return
        self._closed = True
        self.model = None
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
