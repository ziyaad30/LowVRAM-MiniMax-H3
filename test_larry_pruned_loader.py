"""CPU-only smoke test for automatic Larry-pruned H3 Turbo LoRA routing.

Loads one transformer block at a time from the safetensors file and applies
the adapter to small synthetic projection inputs. Does not load the H3 model,
use CUDA, generate media, or write tensor/debug files.
"""
from __future__ import annotations

from pathlib import Path

import torch

from engine.h3_turbo_lora_router import load_h3_turbo_lora


LORA_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"
)


def main() -> int:
    if not LORA_PATH.is_file():
        print(f"[LARRY LOADER TEST] FILE_NOT_FOUND={LORA_PATH}")
        return 2

    adapter = load_h3_turbo_lora(LORA_PATH, strength=1.0)
    block = adapter.load_block("blocks", 0, "cpu")
    tokens = 2

    x = torch.randn(tokens, 5376)
    qkv = torch.zeros(tokens, 3 * 7168)
    block.add_qkv(x, qkv)
    assert tuple(qkv.shape) == (tokens, 21504)

    x_out = torch.randn(tokens, 7168)
    out = torch.zeros(tokens, 5376)
    block.add_linear("out_proj", x_out, out)
    assert tuple(out.shape) == (tokens, 5376)

    x_fc1 = torch.randn(tokens, 5376)
    fc1 = torch.zeros(tokens, 2 * 14336)
    block.add_linear("fc1", x_fc1, fc1)
    assert tuple(fc1.shape) == (tokens, 28672)

    x_fc2 = torch.randn(tokens, 14336)
    fc2 = torch.zeros(tokens, 5376)
    block.add_linear("fc2", x_fc2, fc2)
    assert tuple(fc2.shape) == (tokens, 5376)

    token_refiner = adapter.load_block("token_refiner", 0, "cpu")
    token_qkv = torch.zeros(tokens, 3 * 7168)
    token_refiner.add_qkv(x, token_qkv)
    assert tuple(token_qkv.shape) == (tokens, 21504)

    for name, value in (
        ("qkv", qkv), ("out_proj", out), ("fc1", fc1),
        ("fc2", fc2), ("token_refiner_qkv", token_qkv),
    ):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"{name} produced NaN/Inf")

    print("[LARRY LOADER TEST] main_block=PASS token_refiner=PASS")
    print("[LARRY LOADER TEST] projections=qkv,out_proj,fc1,fc2")
    print("[LARRY LOADER TEST] device=cpu model_loaded=no cuda_used=no")
    print("[LARRY LOADER TEST] RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
