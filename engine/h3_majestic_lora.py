"""Streaming loader for Majestic V3.2 B MiniMax-H3 FL2VA LoRA.

The loader accepts only the validated lora_unet_* / lora_down-up / per-module
alpha inventory. Factors are read from safetensors one active block at a time.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import torch
from safetensors import safe_open

from .h3_lora import H3LoRABlock, HIDDEN, ATTENTION, FFN

NUM_BLOCKS = 50
NUM_REFINER_BLOCKS = 2
TARGETS = {
    "attn_qkv_proj": (HIDDEN, ATTENTION * 3),
    "attn_out_proj": (ATTENTION, HIDDEN),
    "mlp_fc1": (HIDDEN, FFN * 2),
    "mlp_fc2": (FFN, HIDDEN),
}
GLOBALS = {
    "audio_patch_proj": (32, HIDDEN),
    "final_layer_audio_out": (HIDDEN, 32),
}
BLOCK_RE = re.compile(r"^lora_unet_blocks_(\d+)_(attn_qkv_proj|attn_out_proj|mlp_fc1|mlp_fc2)$")
REFINER_RE = re.compile(
    r"^lora_unet_token_refiner_(?:refiner_)?blocks_(\d+)_(attn_qkv_proj|attn_out_proj|mlp_fc1|mlp_fc2)$"
)


class MajesticGlobalAdapter:
    def __init__(self, a, b, scale, device):
        self.a = a
        self.b = b
        self.scale = float(scale)
        self.device = torch.device(device)

    @torch.inference_mode()
    def add(self, x, output):
        if x.device != self.device or output.device != self.device:
            raise RuntimeError("Majestic global adapter device mismatch")
        if x.ndim != 2 or x.shape[1] != self.a.shape[1]:
            raise ValueError(f"Majestic global input mismatch: {tuple(x.shape)}")
        delta = (x @ self.a.T) @ self.b.T
        if delta.shape != output.shape:
            raise ValueError(
                f"Majestic global output mismatch: {tuple(delta.shape)} vs {tuple(output.shape)}"
            )
        output.add_(delta, alpha=self.scale)
        return output


class MajesticV32LoRA:
    supports_token_refiner = True
    """Strict schema validator and one-block-at-a-time Majestic loader."""

    def __init__(self, path: str | Path, strength: float = 1.0):
        self.path = Path(path).expanduser().resolve()
        self.strength = float(strength)
        if not self.path.is_file():
            raise FileNotFoundError(f"Majestic V3.2 B LoRA not found: {self.path}")
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("LoRA strength must be finite and nonnegative")
        self.file_size_bytes = self.path.stat().st_size
        self._module_map = {}
        self._validate()

    @staticmethod
    def _expected_modules():
        modules = {}
        for i in range(NUM_BLOCKS):
            for target, dims in TARGETS.items():
                modules[f"lora_unet_blocks_{i}_{target}"] = ("blocks", i, target, dims)
        for i in range(NUM_REFINER_BLOCKS):
            for target, dims in TARGETS.items():
                modules[f"lora_unet_token_refiner_refiner_blocks_{i}_{target}"] = (
                    "token_refiner", i, target, dims
                )
        modules["lora_unet_audio_patch_proj"] = (
            "global", "audio_patch_proj", "audio_patch_proj", GLOBALS["audio_patch_proj"]
        )
        modules["lora_unet_final_layer_audio_out"] = (
            "global", "final_layer.audio_out", "final_layer_audio_out",
            GLOBALS["final_layer_audio_out"]
        )
        return modules

    @staticmethod
    def _module_name(key):
        suffixes = (".lora_down.weight", ".lora_up.weight", ".alpha")
        for suffix in suffixes:
            if key.endswith(suffix):
                return key[:-len(suffix)]
        return None

    def _validate(self):
        expected_modules = self._expected_modules()
        expected_keys = {
            f"{name}{suffix}"
            for name in expected_modules
            for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha")
        }
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            actual = set(f.keys())
            missing = sorted(expected_keys - actual)
            unexpected = sorted(actual - expected_keys)
            if missing or unexpected:
                # This checkpoint uses lora_unet_token_refiner_blocks_N_*
                # (without the extra "refiner_" segment).
                alternate = {}
                for i in range(NUM_REFINER_BLOCKS):
                    for target, dims in TARGETS.items():
                        alternate[f"lora_unet_token_refiner_blocks_{i}_{target}"] = (
                            "token_refiner", i, target, dims
                        )
                alternate_keys = {
                    f"{name}{suffix}"
                    for name in alternate
                    for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha")
                }
                has_alternate = any(key in actual for key in alternate_keys)
                if not has_alternate:
                    raise ValueError(
                        "Majestic V3.2 B inventory mismatch: "
                        f"expected {len(expected_keys)} tensors, found {len(actual)}; "
                        f"missing={missing[:6]}, unexpected={unexpected[:6]}"
                    )
                expected_modules = {
                    k: v for k, v in expected_modules.items()
                    if not k.startswith("lora_unet_token_refiner_refiner_blocks_")
                }
                expected_modules.update(alternate)
                expected_keys = {
                    f"{name}{suffix}"
                    for name in expected_modules
                    for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha")
                }
                missing = sorted(expected_keys - actual)
                unexpected = sorted(actual - expected_keys)
                if missing or unexpected:
                    raise ValueError(
                        "Majestic V3.2 B inventory mismatch: "
                        f"missing={missing[:6]}, unexpected={unexpected[:6]}"
                    )

            ranks = set()
            alphas = []
            for name, (_, _, _, (input_width, output_width)) in expected_modules.items():
                down_key = name + ".lora_down.weight"
                up_key = name + ".lora_up.weight"
                alpha_key = name + ".alpha"
                down_shape = tuple(f.get_slice(down_key).get_shape())
                up_shape = tuple(f.get_slice(up_key).get_shape())
                if len(down_shape) != 2 or down_shape[1] != input_width:
                    raise ValueError(
                        f"Majestic down shape mismatch: {down_key}={down_shape}, "
                        f"expected [rank,{input_width}]"
                    )
                if up_shape != (output_width, down_shape[0]):
                    raise ValueError(
                        f"Majestic up shape mismatch: {up_key}={up_shape}, "
                        f"expected {(output_width, down_shape[0])}"
                    )
                if f.get_slice(alpha_key).get_shape() not in ([], ()):
                    raise ValueError(f"Majestic alpha must be scalar: {alpha_key}")
                alpha = float(f.get_tensor(alpha_key).float().item())
                if not math.isfinite(alpha) or alpha <= 0:
                    raise ValueError(f"Invalid Majestic alpha {alpha} in {alpha_key}")
                ranks.add(down_shape[0])
                alphas.append(alpha)
                self._module_map[name] = expected_modules[name]

        self.tensor_count = len(expected_keys)
        self.pair_count = len(expected_modules)
        self.ranks = sorted(ranks)
        self.alpha_range = (min(alphas), max(alphas))
        self.global_targets = ["audio_patch_proj", "final_layer.audio_out"]
        print(
            f"[H3 Majestic V3.2 B LoRA] validated {self.path.name}: "
            f"{self.file_size_bytes / (1024 ** 3):.2f} GiB, "
            f"{self.pair_count} modules, ranks={self.ranks}, "
            f"per-module alpha={self.alpha_range[0]:g}..{self.alpha_range[1]:g}, "
            f"strength={self.strength:g}",
            flush=True,
        )

    def _load_pair(self, name, device):
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            a = f.get_tensor(name + ".lora_down.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
            b = f.get_tensor(name + ".lora_up.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
            alpha = float(f.get_tensor(name + ".alpha").float().item())
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError(f"Non-finite Majestic factors: {name}")
        scale = alpha / a.shape[0] * self.strength
        return a, b, scale

    @torch.inference_mode()
    def load_block(self, scope: str, index: int, device):
        if scope not in ("blocks", "token_refiner"):
            raise ValueError(f"Unsupported Majestic block scope: {scope}")
        prefix = (
            f"lora_unet_blocks_{int(index)}_"
            if scope == "blocks"
            else f"lora_unet_token_refiner_refiner_blocks_{int(index)}_"
        )
        if scope == "blocks" and not 0 <= int(index) < NUM_BLOCKS:
            raise ValueError(f"Majestic transformer block out of range: {index}")
        if scope == "token_refiner" and not 0 <= int(index) < NUM_REFINER_BLOCKS:
            raise ValueError(f"Majestic token-refiner block out of range: {index}")
        if scope == "token_refiner" and prefix + "attn_qkv_proj" not in self._module_map:
            prefix = f"lora_unet_token_refiner_blocks_{int(index)}_"
        if index == 0:
            print(
                f"[H3 Majestic V3.2 B LoRA] Loading {scope} factors onto {device} "
                "(one block at a time).",
                flush=True,
            )
        pairs, scales = {}, {}
        for target in TARGETS:
            name = prefix + target
            a, b, scale = self._load_pair(name, device)
            if target == "attn_qkv_proj":
                for projection, part in zip(
                    ("attn.to_q", "attn.to_k", "attn.to_v"),
                    b.split(ATTENTION, dim=0),
                ):
                    pairs[projection] = (a, part.contiguous())
                    scales[projection] = scale
            elif target == "attn_out_proj":
                pairs["attn.to_out.0"] = (a, b)
                scales["attn.to_out.0"] = scale
            elif target == "mlp_fc1":
                pairs["ff.net.0.proj"] = (a, b)
                scales["ff.net.0.proj"] = scale
            elif target == "mlp_fc2":
                pairs["ff.net.2"] = (a, b)
                scales["ff.net.2"] = scale
        return H3LoRABlock(pairs, scales, device)

    @torch.inference_mode()
    def load_global(self, target: str, device="cpu"):
        name = {
            "audio_patch_proj": "lora_unet_audio_patch_proj",
            "final_layer.audio_out": "lora_unet_final_layer_audio_out",
        }.get(target)
        if name is None:
            raise ValueError(f"Unsupported Majestic global target: {target}")
        a, b, scale = self._load_pair(name, device)
        print(
            f"[H3 Majestic V3.2 B LoRA] Loaded global audio adapter '{target}' onto {device}.",
            flush=True,
        )
        return MajesticGlobalAdapter(a, b, scale, device)

    def summary(self):
        return {
            "status": "validated_and_applied",
            "file": self.path.name,
            "size_gib": round(self.file_size_bytes / (1024 ** 3), 3),
            "modules": self.pair_count,
            "ranks": self.ranks,
            "alpha": "per-module alpha/rank",
            "alpha_range": self.alpha_range,
            "global_audio_targets": self.global_targets,
            "strength": self.strength,
            "format": "Majestic V3.2 B lora_unet down/up",
        }
