"""Streaming loader for the sparse Mystic-V5 REF2VA LoRA layout.

The adapter covers transformer blocks 10-49 (MLP FC1/FC2 only) plus the
audio patch projection and final audio output head. It intentionally ignores
untrusted training metadata and uses the standard no-alpha LoRA scale of 1.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors import safe_open

from .h3_lora import H3LoRABlock

HIDDEN = 5376
FFN = 14336
RANK = 16

BLOCK_TARGETS = {
    "mlp.fc1": (HIDDEN, FFN * 2),
    "mlp.fc2": (FFN, HIDDEN),
}
GLOBAL_TARGETS = {
    "audio_patch_proj": (32, HIDDEN),
    "final_layer.audio_out": (HIDDEN, 32),
}


class H3MysticSparseBlock(H3LoRABlock):
    """A block with optional MLP-only factors; absent projections are no-ops."""

    def add_qkv(self, x, output):
        return output

    def add_linear(self, name, x, output):
        target = {
            "out_proj": "attn.to_out.0",
            "fc1": "ff.net.0.proj",
            "fc2": "ff.net.2",
        }.get(name)
        if target is None:
            raise KeyError(f"Unknown H3 LoRA projection: {name}")
        if target not in self.pairs:
            return output
        return super().add_linear(name, x, output)


class H3MysticProjection:
    """Low-rank update for one CPU-streamed global projection."""

    def __init__(self, a, b, scale: float, device):
        self.a = a
        self.b = b
        self.scale = float(scale)
        self.device = torch.device(device)

    @torch.inference_mode()
    def add(self, x, output):
        if x.device != self.device or output.device != self.device:
            raise RuntimeError(
                f"Mystic LoRA projection expected {self.device}, "
                f"got input={x.device}, output={output.device}"
            )
        if x.ndim != 2 or x.shape[1] != self.a.shape[1]:
            raise ValueError(
                f"Mystic LoRA input shape mismatch: {tuple(x.shape)} "
                f"vs [tokens,{self.a.shape[1]}]"
            )
        hidden = torch.matmul(x, self.a.transpose(0, 1))
        delta = torch.matmul(hidden, self.b.transpose(0, 1)) * self.scale
        if delta.shape != output.shape:
            raise ValueError(
                f"Mystic LoRA delta {tuple(delta.shape)} "
                f"does not match projection output {tuple(output.shape)}"
            )
        output.add_(delta)
        return output


class H3MysticRef2VALoRA:
    """Validates and streams Mystic-V5 REF2VA factors one block at a time."""

    def __init__(self, path: str | Path, strength: float = 1.0):
        self.path = Path(path).expanduser().resolve()
        self.strength = float(strength)
        if not self.path.is_file():
            raise FileNotFoundError(f"Mystic REF2VA LoRA not found: {self.path}")
        if not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("LoRA strength must be finite and nonnegative")
        self.file_size_bytes = self.path.stat().st_size
        self.pair_count = 0
        self.rank = RANK
        self._validate()

    @staticmethod
    def _block_prefix(index: int) -> str:
        return f"diffusion_model.blocks.{int(index)}"

    def _expected_specs(self):
        specs = {}
        for index in range(10, 50):
            prefix = self._block_prefix(index)
            for target, (input_width, output_width) in BLOCK_TARGETS.items():
                specs[f"{prefix}.{target}"] = (input_width, output_width)
        for target, dimensions in GLOBAL_TARGETS.items():
            specs[f"diffusion_model.{target}"] = dimensions
        return specs

    def _validate(self):
        specs = self._expected_specs()
        expected = {
            f"{base}.{suffix}"
            for base in specs
            for suffix in ("lora_A.weight", "lora_B.weight")
        }
        ranks = set()
        with safe_open(str(self.path), framework="pt", device="cpu") as checkpoint:
            actual = set(checkpoint.keys())
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            if missing or unexpected:
                raise ValueError(
                    "Mystic REF2VA tensor inventory mismatch: "
                    f"expected {len(expected)} factor tensors, found {len(actual)}; "
                    f"missing={missing[:8]}, unexpected={unexpected[:8]}"
                )

            for base, (input_width, output_width) in specs.items():
                a_name = f"{base}.lora_A.weight"
                b_name = f"{base}.lora_B.weight"
                a_shape = tuple(checkpoint.get_slice(a_name).get_shape())
                b_shape = tuple(checkpoint.get_slice(b_name).get_shape())
                if len(a_shape) != 2 or a_shape[1] != input_width:
                    raise ValueError(
                        f"Mystic LoRA A shape mismatch: {a_name}={a_shape}; "
                        f"expected [rank,{input_width}]"
                    )
                if len(b_shape) != 2 or b_shape != (output_width, a_shape[0]):
                    raise ValueError(
                        f"Mystic LoRA B shape mismatch: {b_name}={b_shape}; "
                        f"expected [{output_width},{a_shape[0]}]"
                    )
                ranks.add(a_shape[0])

            if ranks != {RANK}:
                raise ValueError(
                    f"Mystic REF2VA rank mismatch: expected {RANK}, got {sorted(ranks)}"
                )
            self.metadata = checkpoint.metadata() or {}

        self.pair_count = len(specs)
        self.block_pair_count = 80
        self.global_pair_count = 2
        self.ranks = sorted(ranks)
        print(
            f"[Mystic REF2VA LoRA] validated {self.path.name}: "
            f"{self.pair_count} pairs (80 MLP + 2 audio globals), "
            f"rank={self.rank}, alpha=rank default, strength={self.strength:g}",
            flush=True,
        )

    def summary(self) -> dict:
        return {
            "status": "validated",
            "file": self.path.name,
            "size_gib": round(self.file_size_bytes / (1024 ** 3), 3),
            "target_pairs": self.pair_count,
            "transformer_blocks": [10, 49],
            "targets": ["mlp.fc1", "mlp.fc2"],
            "global_targets": list(GLOBAL_TARGETS),
            "rank": self.rank,
            "alpha": "rank default (no alpha tensors)",
            "strength": self.strength,
            "format": "ComfyUI generic sparse REF2VA LoRA",
        }

    @torch.inference_mode()
    def load_block(self, scope: str, index: int, device: str | torch.device):
        device = torch.device(device)
        if scope != "blocks" or not 10 <= int(index) <= 49:
            return H3MysticSparseBlock({}, {}, device)

        prefix = self._block_prefix(index)
        pairs, scales = {}, {}
        with safe_open(str(self.path), framework="pt", device="cpu") as checkpoint:
            for target in BLOCK_TARGETS:
                base = f"{prefix}.{target}"
                a = checkpoint.get_tensor(f"{base}.lora_A.weight").to(
                    device=device, dtype=torch.float32
                ).contiguous()
                b = checkpoint.get_tensor(f"{base}.lora_B.weight").to(
                    device=device, dtype=torch.float32
                ).contiguous()
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise FloatingPointError(f"Non-finite Mystic factors in {base}")
                pairs[
                    "ff.net.0.proj" if target == "mlp.fc1" else "ff.net.2"
                ] = (a, b)
                # No alpha tensor is present: standard LoRA alpha defaults to rank.
                scales[
                    "ff.net.0.proj" if target == "mlp.fc1" else "ff.net.2"
                ] = self.strength

        if int(index) == 10:
            print("[Mystic REF2VA LoRA] streaming MLP factors from block 10 onward.", flush=True)
        return H3MysticSparseBlock(pairs, scales, device)

    @torch.inference_mode()
    def load_global(self, target: str, device: str | torch.device):
        if target not in GLOBAL_TARGETS:
            return None
        base = f"diffusion_model.{target}"
        device = torch.device(device)
        with safe_open(str(self.path), framework="pt", device="cpu") as checkpoint:
            a = checkpoint.get_tensor(f"{base}.lora_A.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
            b = checkpoint.get_tensor(f"{base}.lora_B.weight").to(
                device=device, dtype=torch.float32
            ).contiguous()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError(f"Non-finite Mystic factors in {base}")
        print(f"[Mystic REF2VA LoRA] loaded global adapter: {target}.", flush=True)
        return H3MysticProjection(a, b, self.strength, device)


def is_mystic_ref2va_lora(path: str | Path) -> bool:
    """Identify this sparse layout from its actual global target, not metadata."""
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise FileNotFoundError(f"LoRA not found: {candidate}")
    with safe_open(str(candidate), framework="pt", device="cpu") as checkpoint:
        return "diffusion_model.audio_patch_proj.lora_A.weight" in checkpoint.keys()
