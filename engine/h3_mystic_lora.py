"""Mystic-V5 adapter loader and structural execution test for standalone H3.

This adapter is intentionally separate from the production/Turbo LoRA loaders.
No alpha tensors are present; scaling defaults to alpha=rank (scale 1.0),
and untrusted training metadata is ignored.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors import safe_open

from .h3_lora import H3LoRABlock, HIDDEN, ATTENTION, FFN

RANK = 16
NUM_BLOCKS = 50
TARGETS = {
    "attn.qkv_proj": (HIDDEN, ATTENTION * 3),
    "attn.out_proj": (ATTENTION, HIDDEN),
    "mlp.fc1": (HIDDEN, FFN * 2),
    "mlp.fc2": (FFN, HIDDEN),
}
GLOBALS = {
    "audio_patch_proj": (32, HIDDEN),
    "final_layer.audio_out": (HIDDEN, 32),
}


class MysticGlobalAdapter:
    def __init__(self, a, b, scale, device):
        self.a = a
        self.b = b
        self.scale = float(scale)
        self.device = torch.device(device)

    @torch.inference_mode()
    def add(self, x, output):
        if x.device != self.device or output.device != self.device:
            raise RuntimeError("Mystic global adapter device mismatch")
        if x.ndim != 2 or x.shape[1] != self.a.shape[1]:
            raise ValueError(f"Mystic global input mismatch: {tuple(x.shape)}")
        delta = (x @ self.a.T) @ self.b.T
        if delta.shape != output.shape:
            raise ValueError(
                f"Mystic global output mismatch: {tuple(delta.shape)} vs {tuple(output.shape)}"
            )
        output.add_(delta, alpha=self.scale)
        return output


class MysticV5LoRA:
    """Strict, one-block-at-a-time loader for this exact H3 adapter schema."""

    def __init__(self, path: str | Path, strength: float = 1.0):
        self.path = Path(path).expanduser().resolve()
        self.strength = float(strength)
        if not self.path.is_file():
            raise FileNotFoundError(f"Mystic-V5 LoRA not found: {self.path}")
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("LoRA strength must be finite and nonnegative")
        self.alpha = float(RANK)  # no alpha tensors; ignore spoofed metadata
        self.scale = self.alpha / RANK * self.strength
        self._validate()

    @staticmethod
    def _block_prefix(index: int) -> str:
        return f"diffusion_model.blocks.{int(index)}"

    @staticmethod
    def _global_prefix(name: str) -> str:
        if name not in GLOBALS:
            raise ValueError(f"Unsupported Mystic global target: {name}")
        return f"diffusion_model.{name}"

    def _validate(self):
        expected = {}
        for index in range(NUM_BLOCKS):
            prefix = self._block_prefix(index)
            for target, (input_width, output_width) in TARGETS.items():
                base = f"{prefix}.{target}"
                expected[f"{base}.lora_A.weight"] = (RANK, input_width)
                expected[f"{base}.lora_B.weight"] = (output_width, RANK)
        for target, (input_width, output_width) in GLOBALS.items():
            base = self._global_prefix(target)
            expected[f"{base}.lora_A.weight"] = (RANK, input_width)
            expected[f"{base}.lora_B.weight"] = (output_width, RANK)

        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            actual = set(f.keys())
            missing = sorted(set(expected) - actual)
            unexpected = sorted(actual - set(expected))
            if missing or unexpected:
                raise ValueError(
                    "Mystic-V5 inventory mismatch: "
                    f"missing={missing[:6]}, unexpected={unexpected[:6]}"
                )
            for key, wanted in expected.items():
                shape = tuple(f.get_slice(key).get_shape())
                if shape != wanted:
                    raise ValueError(f"Mystic-V5 shape mismatch: {key}={shape}, expected={wanted}")
        self.tensor_count = len(expected)
        self.block_count = NUM_BLOCKS
        self.global_targets = list(GLOBALS)
        self._logged_global_loads = set()

    def _load_pair(self, base: str, device):
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            a = f.get_tensor(base + ".lora_A.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
            b = f.get_tensor(base + ".lora_B.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError(f"Non-finite Mystic-V5 factors: {base}")
        return a, b

    @torch.inference_mode()
    def load_block(self, scope: str, index: int, device):
        if scope != "blocks" or not 0 <= int(index) < NUM_BLOCKS:
            raise ValueError(f"Mystic-V5 supports blocks 0-{NUM_BLOCKS - 1}, got {scope}:{index}")
        prefix = self._block_prefix(index)
        if int(index) == 0:
            print(
                f"[H3 Mystic-V5 LoRA] Loading transformer adapter factors onto {device} "
                f"(block 0/{NUM_BLOCKS - 1}; one block at a time).",
                flush=True,
            )
        pairs, scales = {}, {}
        for target in TARGETS:
            a, b = self._load_pair(f"{prefix}.{target}", device)
            if target == "attn.qkv_proj":
                for name, part in zip(
                    ("attn.to_q", "attn.to_k", "attn.to_v"),
                    b.split(ATTENTION, dim=0),
                ):
                    pairs[name] = (a, part.contiguous())
                    scales[name] = self.scale
            elif target == "attn.out_proj":
                pairs["attn.to_out.0"] = (a, b)
                scales["attn.to_out.0"] = self.scale
            elif target == "mlp.fc1":
                # Preserve checkpoint order; no unverified gate/value permutation.
                pairs["ff.net.0.proj"] = (a, b)
                scales["ff.net.0.proj"] = self.scale
            elif target == "mlp.fc2":
                pairs["ff.net.2"] = (a, b)
                scales["ff.net.2"] = self.scale
        return H3LoRABlock(pairs, scales, device)

    @torch.inference_mode()
    def load_global(self, target: str, device="cpu"):
        if target not in self._logged_global_loads:
            print(
                f"[H3 Mystic-V5 LoRA] Loading global audio adapter '{target}' onto {device}.",
                flush=True,
            )
            self._logged_global_loads.add(target)
        a, b = self._load_pair(self._global_prefix(target), device)
        return MysticGlobalAdapter(a, b, self.scale, device)

    def summary(self) -> dict:
        return {
            "status": "validated_and_applied",
            "file": self.path.name,
            "tensor_count": self.tensor_count,
            "transformer_blocks": self.block_count,
            "global_audio_targets": self.global_targets,
            "rank": RANK,
            "alpha_assumption": "alpha=rank=16; no alpha tensors; training metadata ignored",
            "strength": self.strength,
            "gate_value_order": "checkpoint order preserved",
        }
