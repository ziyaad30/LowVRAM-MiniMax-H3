"""Streaming loader for Larry's pruned ComfyUI MiniMax-H3 Turbo LoRA.

The file contains exactly the 208 attention/MLP/token-refiner A/B pairs
compatible with the pruned H3 checkpoint. Its published conversion has no
per-layer alpha tensors; Larry's documented convention is alpha = rank.
Only the active block's factors are materialized.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors import safe_open

from .h3_comfy_lora import H3ComfyTurboLoRA, TARGETS, INNER
from .h3_lora import H3LoRABlock


class H3LarryPrunedTurboLoRA(H3ComfyTurboLoRA):
    """Larry v4 step-600 EMA pruned-ComfyUI adapter; no full-file load."""

    def _validate(self):
        expected = set()
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            actual = set(f.keys())
            for scope, count in (("blocks", 50), ("token_refiner.blocks", 2)):
                for index in range(count):
                    prefix = (
                        f"diffusion_model.{scope}.{index}"
                    )
                    for target, (input_width, output_width) in TARGETS.items():
                        base = f"{prefix}.{target}"
                        a_key = f"{base}.lora_A.weight"
                        b_key = f"{base}.lora_B.weight"
                        expected.update((a_key, b_key))
                        if a_key not in actual or b_key not in actual:
                            continue
                        a_shape = tuple(f.get_slice(a_key).get_shape())
                        b_shape = tuple(f.get_slice(b_key).get_shape())
                        if len(a_shape) != 2 or a_shape[1] != input_width:
                            raise ValueError(
                                f"Invalid Larry LoRA A shape: {a_key}={a_shape}, "
                                f"expected [rank,{input_width}]"
                            )
                        if b_shape != (output_width, a_shape[0]):
                            raise ValueError(
                                f"Invalid Larry LoRA B shape: {b_key}={b_shape}, "
                                f"expected {(output_width, a_shape[0])}"
                            )
                        self._rank_seen.add(a_shape[0]) if hasattr(self, "_rank_seen") else None

            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            if missing or unexpected:
                raise ValueError(
                    "Larry-pruned LoRA inventory mismatch: "
                    f"expected 416 factor tensors, found {len(actual)}; "
                    f"missing={missing[:5]}, unexpected={unexpected[:5]}"
                )

            ranks = set()
            for key in expected:
                if key.endswith(".lora_A.weight"):
                    ranks.add(tuple(f.get_slice(key).get_shape())[0])
            if len(ranks) != 1:
                raise ValueError(f"Larry-pruned LoRA must use one rank; found {sorted(ranks)}")
            self.ranks = sorted(ranks)
            self.rank = self.ranks[0]
            if self.rank <= 0:
                raise ValueError(f"Invalid Larry LoRA rank: {self.rank}")
            self.pair_count = len(expected) // 2
            self.base_modules = self.pair_count
            self.projection_updates = self.pair_count + 2 * 52
            self.metadata = f.metadata() or {}

        print(
            f"[H3 Larry Turbo LoRA] validated {self.path.name}: "
            f"{self.file_size_bytes / (1024 ** 3):.2f} GiB, "
            f"{self.pair_count} A/B pairs, rank={self.rank}, "
            f"alpha=rank, strength={self.strength:g}",
            flush=True,
        )

    def summary(self) -> dict:
        return {
            "status": "validated_and_applied",
            "file": self.path.name,
            "size_gib": round(self.file_size_bytes / (1024 ** 3), 3),
            "projection_pairs": self.pair_count,
            "ranks": self.ranks,
            "alpha": "rank",
            "strength": self.strength,
            "format": "Larry pruned ComfyUI H3 Turbo",
        }

    @torch.inference_mode()
    def load_block(self, scope: str, index: int, device: str | torch.device):
        if scope == "blocks":
            prefix = f"diffusion_model.blocks.{int(index)}"
        elif scope == "token_refiner":
            prefix = f"diffusion_model.token_refiner.blocks.{int(index)}"
        else:
            raise ValueError(f"Unsupported Larry LoRA scope: {scope}")

        if index == 0:
            print(
                f"[H3 Larry Turbo LoRA] Loading {scope} factors onto {device} "
                f"(block 0; alpha=rank={self.rank}).",
                flush=True,
            )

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
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise FloatingPointError(f"Non-finite Larry LoRA factors in {base}")

                scale = self.rank / a.shape[0] * self.strength
                if target == "attn.qkv_proj":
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
                    pairs["ff.net.0.proj"] = (a, b)
                    scales["ff.net.0.proj"] = scale
                elif target == "mlp.fc2":
                    pairs["ff.net.2"] = (a, b)
                    scales["ff.net.2"] = scale

        return H3LoRABlock(pairs, scales, device)
