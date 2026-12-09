"""Streaming loader for ComfyUI-format MiniMax-H3 fused-projection Turbo LoRAs.

Only one transformer's factors are materialized at a time; the adapter is
never loaded as a single state-dict. The tensor schema and dimensions, rather
than the filename or base_model metadata label, determine acceptance.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors import safe_open

from .h3_lora import H3LoRABlock

INNER = 7168
HIDDEN = 5376
FFN = 14336

# ComfyUI reference-tree targets and their fused matrix dimensions.
TARGETS = {
    "attn.qkv_proj": (HIDDEN, INNER * 3),
    "attn.out_proj": (INNER, HIDDEN),
    "mlp.fc1": (HIDDEN, FFN * 2),
    "mlp.fc2": (FFN, HIDDEN),
}


class H3ComfyTurboLoRA:
    def __init__(self, path: str | Path, strength: float = 1.0):
        self.path = Path(path).expanduser().resolve()
        self.strength = float(strength)
        if not self.path.is_file():
            raise FileNotFoundError(f"Turbo LoRA not found: {self.path}")
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("LoRA strength must be finite and nonnegative")
        self.file_size_bytes = self.path.stat().st_size
        self.pair_count = 0
        self._validate()

    @staticmethod
    def _prefix(scope: str, index: int) -> str:
        if scope == "blocks":
            return f"diffusion_model.blocks.{int(index)}"
        if scope == "token_refiner":
            return f"diffusion_model.token_refiner.blocks.{int(index)}"
        raise ValueError(f"Unsupported LoRA scope: {scope}")

    def _validate(self):
        expected = set()
        specs = {}
        for scope, count in (("blocks", 50), ("token_refiner", 2)):
            for index in range(count):
                prefix = self._prefix(scope, index)
                for target, (input_width, output_width) in TARGETS.items():
                    base = f"{prefix}.{target}"
                    a_key = f"{base}.lora_A.weight"
                    b_key = f"{base}.lora_B.weight"
                    alpha_key = f"{base}.alpha"
                    expected.update((a_key, b_key, alpha_key))
                    specs[a_key] = input_width
                    specs[b_key] = (output_width, input_width)
                    specs[alpha_key] = ()

        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            actual = set(f.keys())
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            if missing or unexpected:
                raise ValueError(
                    "ComfyUI fused Turbo LoRA inventory mismatch: "
                    f"expected {len(expected)} tensors, found {len(actual)}; "
                    f"missing={missing[:6]}, unexpected={unexpected[:6]}"
                )
            ranks = set()
            for key in sorted(expected):
                shape = tuple(f.get_slice(key).get_shape())
                if key.endswith(".lora_A.weight"):
                    expected_input = specs[key]
                    if len(shape) != 2 or shape[1] != expected_input:
                        raise ValueError(
                            f"Invalid LoRA A shape: {key}={shape}, "
                            f"expected [rank,{expected_input}]"
                        )
                    ranks.add(shape[0])
                elif key.endswith(".lora_B.weight"):
                    wanted = specs[key]
                    a_key = key.replace(".lora_B.", ".lora_A.")
                    a_shape = tuple(f.get_slice(a_key).get_shape())
                    if len(shape) != 2 or shape != (wanted[0], a_shape[0]):
                        raise ValueError(
                            f"Invalid LoRA B shape: {key}={shape}, "
                            f"expected {(wanted[0], a_shape[0])}"
                        )
                elif shape != ():
                    raise ValueError(f"Invalid LoRA alpha shape: {key}={shape}")
            self.ranks = sorted(ranks)
            self.pair_count = len(expected) // 3
            self.base_modules = self.pair_count
            self.projection_updates = self.pair_count + 2 * 52
            self.metadata = f.metadata() or {}

        print(
            f"[H3 Turbo LoRA] validated {self.path.name}: "
            f"{self.file_size_bytes / (1024 ** 3):.2f} GiB, "
            f"{self.base_modules} fused target modules / {self.projection_updates} projection updates, ranks={self.ranks}, "
            f"strength={self.strength:g}",
            flush=True,
        )

    def summary(self) -> dict:
        return {
            "status": "validated_and_applied",
            "file": self.path.name,
            "size_gib": round(self.file_size_bytes / (1024 ** 3), 3),
            "fused_target_modules": self.base_modules,
            "projection_updates": self.projection_updates,
            "ranks": self.ranks,
            "strength": self.strength,
            "format": "ComfyUI fused-QKV safetensors",
        }

    @torch.inference_mode()
    def load_block(self, scope: str, index: int, device: str | torch.device):
        prefix = self._prefix(scope, index)
        if index == 0:
            print(f"[H3 Turbo LoRA] Loading {scope} adapter factors onto {device} (block 0).", flush=True)
        pairs = {}
        scales = {}
        device = torch.device(device)
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            for target in TARGETS:
                base = f"{prefix}.{target}"
                a = f.get_tensor(f"{base}.lora_A.weight").to(
                    device=device, dtype=torch.float32
                ).contiguous()
                b = f.get_tensor(f"{base}.lora_B.weight").to(
                    device=device, dtype=torch.float32
                ).contiguous()
                alpha = float(f.get_tensor(f"{base}.alpha").float().item())
                if not math.isfinite(alpha) or alpha <= 0:
                    raise ValueError(f"Invalid alpha for {base}: {alpha}")
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise FloatingPointError(f"Non-finite LoRA factors in {base}")
                scale = alpha / a.shape[0] * self.strength

                if target == "attn.qkv_proj":
                    if b.shape[0] != INNER * 3:
                        raise ValueError(f"Invalid fused QKV B shape for {base}: {tuple(b.shape)}")
                    for name, part in zip(
                        ("attn.to_q", "attn.to_k", "attn.to_v"),
                        b.split(INNER, dim=0),
                    ):
                        pairs[name] = (a, part.contiguous())
                        scales[name] = scale
                elif target == "attn.out_proj":
                    pairs["attn.to_out.0"] = (a, b)
                    scales["attn.to_out.0"] = scale
                elif target == "mlp.fc1":
                    # The ComfyUI reference checkpoint stores H3's native [gate; value] order.
                    pairs["ff.net.0.proj"] = (a, b)
                    scales["ff.net.0.proj"] = scale
                elif target == "mlp.fc2":
                    pairs["ff.net.2"] = (a, b)
                    scales["ff.net.2"] = scale

        return H3LoRABlock(pairs, scales, device)
