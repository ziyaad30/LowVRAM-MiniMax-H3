"""Select a supported H3 Turbo LoRA loader from tensor structure, not filename."""
from __future__ import annotations

from pathlib import Path

from safetensors import safe_open

from .h3_comfy_lora import H3ComfyTurboLoRA, TARGETS
from .h3_larry_pruned_lora import H3LarryPrunedTurboLoRA
from .h3_majestic_lora import MajesticV32LoRA


def _larry_pruned_inventory(path: Path) -> bool:
    expected = set()
    for scope, count in (("blocks", 50), ("token_refiner.blocks", 2)):
        for index in range(count):
            prefix = f"diffusion_model.{scope}.{index}"
            for target in TARGETS:
                base = f"{prefix}.{target}"
                expected.add(f"{base}.lora_A.weight")
                expected.add(f"{base}.lora_B.weight")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return set(f.keys()) == expected


def _majestic_inventory(path: Path) -> bool:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
    return (
        len(keys) > 0
        and any(key.startswith("lora_unet_") for key in keys)
        and any(key.endswith(".lora_down.weight") for key in keys)
        and any(key.endswith(".lora_up.weight") for key in keys)
        and any(key.endswith(".alpha") for key in keys)
    )


def load_h3_turbo_lora(path: str | Path, strength: float = 1.0):
    """Auto-route known schemas; preserve the existing ComfyUI route."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Turbo LoRA not found: {resolved}")

    if _majestic_inventory(resolved):
        print(
            "[H3 Turbo LoRA Router] Detected Majestic lora_unet down/up schema; "
            "selecting per-module-alpha loader.",
            flush=True,
        )
        return MajesticV32LoRA(resolved, strength=strength)

    if _larry_pruned_inventory(resolved):
        print(
            "[H3 Turbo LoRA Router] Detected Larry-pruned ComfyUI schema "
            "(416 factors, no alpha tensors); selecting alpha=rank loader.",
            flush=True,
        )
        return H3LarryPrunedTurboLoRA(resolved, strength=strength)

    print(
        "[H3 Turbo LoRA Router] Using existing ComfyUI fused-projection loader.",
        flush=True,
    )
    return H3ComfyTurboLoRA(resolved, strength=strength)
