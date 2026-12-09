"""Standalone MiniMax H3 DAC audio-VAE encoder for synchronized guide latents.

Architecture follows Comfy-Org/ComfyUI's MiniMax H3 audio_vae.py. It is
independent of ComfyUI and runs on CPU to preserve the 4 GB CUDA budget.
"""
from __future__ import annotations

import gc
import math
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def _snake(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    value = torch.sin(alpha * x)
    return value.mul(value).mul((beta + 1e-9).reciprocal()).add(x)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.to(device=x.device, dtype=x.dtype)
        return _snake(x, alpha, alpha)


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1):
        super().__init__()
        padding = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=padding),
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return y.add_(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int = 16, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            nn.Conv1d(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int = 64, strides=(2, 4, 4, 5, 5), d_latent: int = 2048):
        super().__init__()
        block = [nn.Conv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride=stride))
        block.extend((Snake1d(d_model), nn.Conv1d(d_model, d_latent, kernel_size=3, padding=1)))
        self.block = nn.Sequential(*block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GeGluMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.w2(self.act(self.w0(x)).mul_(self.w1(x)))


class CausalAttention(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int):
        super().__init__()
        self.head_dim = in_dim // num_heads
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.empty(in_dim))
        self.v_bias = nn.Parameter(torch.empty(in_dim))
        self.register_buffer("zero_k_bias", torch.zeros(in_dim), persistent=False)
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)).to(x)
        qkv = F.linear(x, self.qkv.weight.to(x), bias)
        q, k, v = qkv.reshape(
            batch, tokens, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        pooled = F.adaptive_avg_pool1d(attended.mean(dim=1), self.out_dim)
        return self.proj(pooled)


class AttnProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int, mlp_ratio: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = CausalAttention(in_dim, out_dim, num_heads)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.mlp = GeGluMlp(out_dim, int(out_dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.norm3(x)).add_(self.attn(self.norm1(x)))
        return x.add_(self.mlp(self.norm2(x)))


class MiniMaxH3AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.sample_rate = 32000
        self.hop_length = 800
        self.encoder = Encoder(64, (2, 4, 4, 5, 5), 2048)
        self.pre_block = AttnProjection(2048, 32, num_heads=8)
        self.mean_proj = nn.Conv1d(32, 32, 1)
        self.register_buffer("latents_mean", torch.empty(32))
        self.register_buffer("latents_std", torch.empty(32))

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode stereo [B,2,L] float waveform in [-1,1] to [B,32,2,T]."""
        if waveform.ndim != 3 or waveform.shape[1] != 2:
            raise ValueError(f"Expected stereo waveform [B,2,L], got {tuple(waveform.shape)}")
        if waveform.shape[-1] < 1:
            raise ValueError("Audio reference is empty")
        batch, stereo, length = waveform.shape
        right_pad = (-length) % self.hop_length
        if right_pad:
            waveform = F.pad(waveform, (0, right_pad))
        x = waveform.reshape(batch * stereo, 1, -1)
        x = self.encoder(x)
        x = self.pre_block(x.transpose(1, 2)).transpose(1, 2)
        z = self.mean_proj(x)
        mean = self.latents_mean.view(1, -1, 1).to(z)
        std = self.latents_std.view(1, -1, 1).to(z)
        z = (z - mean) / std
        return z.reshape(batch, stereo, 32, z.shape[-1]).permute(0, 2, 1, 3).contiguous()


def load_audio_encoder_checkpoint(model: MiniMaxH3AudioEncoder, checkpoint_path: str | Path):
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"AudioVAE checkpoint not found: {path}")
    expected = model.state_dict()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        candidates = [key[:-len("dec_in_proj.weight")] for key in keys if key.endswith("dec_in_proj.weight")]
        if len(candidates) != 1:
            raise RuntimeError(f"Could not identify audio checkpoint prefix: {candidates}")
        prefix = candidates[0]
        missing = [
            name for name in expected
            if name != "pre_block.attn.zero_k_bias" and prefix + name not in keys
        ]
        if missing:
            raise RuntimeError(
                "AudioVAE checkpoint is missing encoder tensors: "
                + ", ".join(missing[:16])
            )
        with torch.no_grad():
            for name, target in expected.items():
                if name == "pre_block.attn.zero_k_bias":
                    continue
                source_name = prefix + name
                tensor = handle.get_tensor(source_name)
                if tuple(tensor.shape) != tuple(target.shape):
                    raise RuntimeError(
                        f"AudioVAE encoder shape mismatch for {name}: "
                        f"{tuple(tensor.shape)} vs {tuple(target.shape)}"
                    )
                target.copy_(tensor.to(device=target.device, dtype=target.dtype))
            # The official module registers this fixed key bias as a buffer.
            # Some checkpoint exports omit it; zero is the defined fallback.
            zero_name = prefix + "pre_block.attn.zero_k_bias"
            if zero_name in keys:
                zero_bias = handle.get_tensor(zero_name)
                if tuple(zero_bias.shape) != tuple(model.pre_block.attn.zero_k_bias.shape):
                    raise RuntimeError("AudioVAE zero-key bias has an unexpected shape.")
                model.pre_block.attn.zero_k_bias.copy_(zero_bias.to(model.pre_block.attn.zero_k_bias))
    return model


class H3AudioEncoder:
    """CPU-first H3 audio reference encoder loaded from the shared AudioVAE file."""

    def __init__(self, checkpoint: str | Path):
        self.model = MiniMaxH3AudioEncoder().cpu().float()
        load_audio_encoder_checkpoint(self.model, checkpoint)
        self.model.eval().requires_grad_(False)
        self._closed = False

    @torch.inference_mode()
    def encode_wav(self, path: str | Path, *, expected_tokens: int | None = None) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("H3 audio encoder is closed")
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            rate = wav.getframerate()
            width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())
        if channels != 2 or rate != 32000 or width != 2:
            raise ValueError("Guide WAV must be 32 kHz, stereo, 16-bit PCM")
        pcm = np.frombuffer(frames, dtype="<i2").reshape(-1, 2).copy()
        waveform = torch.from_numpy(pcm.T).unsqueeze(0).float().div_(32768.0)
        latent = self.model.encode(waveform)
        if expected_tokens is not None:
            if latent.shape[-1] < expected_tokens:
                raise RuntimeError(
                    f"Audio guide encoded to {latent.shape[-1]} tokens; expected at least {expected_tokens}"
                )
            latent = latent[..., :expected_tokens].contiguous()
        if latent.shape[:3] != (1, 32, 2) or not bool(torch.isfinite(latent).all().item()):
            raise RuntimeError(f"Invalid H3 audio guide latent: {tuple(latent.shape)}")
        return latent

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.model = None
        gc.collect()
