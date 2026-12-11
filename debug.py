"""Reusable MiniMax-H3 LoRA diagnostic.

Run this file from the repository root with the PyCharm Run button.
The default test audits the local MysticXXX_MMH3-V5 safetensors checkpoint.
It reads tensor names, shapes, and metadata only: no CUDA, model loading,
generation, sparse-attention tests, or file writes.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from safetensors import safe_open

from engine.h3_mystic_lora import GLOBALS, NUM_BLOCKS, RANK, TARGETS


# ----------------------------- CONFIG ---------------------------------
LORA_DIRECTORY = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\loras")
MYSTIC_CHECKPOINT = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Mystic-V5.safetensors")
OFFICIAL_MYSTIC_FL2VA_V5_SHA256 = "4168917daeb6e570a004bc6994f73d091b9f3e887f7e946bd00c0f2f7573e5f3"
# ----------------------------------------------------------------------


def find_checkpoint() -> Path:
    if MYSTIC_CHECKPOINT:
        checkpoint = Path(MYSTIC_CHECKPOINT).expanduser()
    else:
        matches = sorted(LORA_DIRECTORY.glob("*Mystic*V5*.safetensors"))
        if len(matches) != 1:
            raise RuntimeError(
                "Expected exactly one *Mystic*V5*.safetensors file in "
                f"{LORA_DIRECTORY}; found {len(matches)}. Set MYSTIC_CHECKPOINT "
                "at the top of debug.py to the exact checkpoint path."
            )
        checkpoint = matches[0]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Mystic-V5 checkpoint not found: {checkpoint}")
    return checkpoint


def expected_inventory() -> dict[str, tuple[int, int]]:
    expected = {}
    for index in range(NUM_BLOCKS):
        prefix = f"diffusion_model.blocks.{index}"
        for target, (input_width, output_width) in TARGETS.items():
            base = f"{prefix}.{target}"
            expected[f"{base}.lora_A.weight"] = (RANK, input_width)
            expected[f"{base}.lora_B.weight"] = (output_width, RANK)
    for target, (input_width, output_width) in GLOBALS.items():
        base = f"diffusion_model.{target}"
        expected[f"{base}.lora_A.weight"] = (RANK, input_width)
        expected[f"{base}.lora_B.weight"] = (output_width, RANK)
    return expected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_mystic_v5_audit() -> None:
    checkpoint = find_checkpoint()
    checkpoint_sha256 = sha256_file(checkpoint)
    fl2va_hash_match = checkpoint_sha256.lower() == OFFICIAL_MYSTIC_FL2VA_V5_SHA256
    expected = expected_inventory()

    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        actual = set(handle.keys())
        metadata = handle.metadata() or {}
        missing = sorted(set(expected) - actual)
        unexpected = sorted(actual - set(expected))
        shape_errors = []
        ranks = set()
        pair_count = 0

        for base in sorted({key.rsplit(".lora_", 1)[0] for key in expected}):
            a_key = base + ".lora_A.weight"
            b_key = base + ".lora_B.weight"
            if a_key not in actual or b_key not in actual:
                continue
            a_shape = tuple(handle.get_slice(a_key).get_shape())
            b_shape = tuple(handle.get_slice(b_key).get_shape())
            pair_count += 1
            if len(a_shape) == 2:
                ranks.add(a_shape[0])
            if a_shape != expected[a_key]:
                shape_errors.append({"tensor": a_key, "actual": a_shape, "expected": expected[a_key]})
            if b_shape != expected[b_key]:
                shape_errors.append({"tensor": b_key, "actual": b_shape, "expected": expected[b_key]})

    block_ids = set()
    for key in actual:
        match = re.match(r"^diffusion_model\.blocks\.(\d+)\.", key)
        if match:
            block_ids.add(int(match.group(1)))

    alpha_metadata = {
        key: value for key, value in metadata.items()
        if "alpha" in key.lower() or "rank" in key.lower()
    }
    alpha_tensors = sorted(
        key for key in actual
        if key.lower().endswith((".alpha", ".lora_alpha"))
    )
    inventory_ok = not missing and not unexpected and not shape_errors
    print(json.dumps({
        "status": "PASS_SCHEMA" if inventory_ok else "MISMATCH",
        "test": "MysticXXX_MMH3-V5 read-only LoRA audit",
        "file": checkpoint.name,
        "sha256": checkpoint_sha256,
        "official_fl2va_sha256_match": fl2va_hash_match,
        "variant_identification": "FL2VA (exact official SHA256 match)" if fl2va_hash_match else "Unconfirmed (SHA256 does not match the official FL2VA file)",
        "size_gib": round(checkpoint.stat().st_size / (1024 ** 3), 3),
        "tensor_count": len(actual),
        "expected_tensor_count": len(expected),
        "adapter_pairs_found": pair_count,
        "expected_adapter_pairs": len(expected) // 2,
        "transformer_blocks_found": len(block_ids),
        "transformer_block_range": [min(block_ids), max(block_ids)] if block_ids else None,
        "global_audio_targets_found": [
            target for target in GLOBALS
            if f"diffusion_model.{target}.lora_A.weight" in actual
            and f"diffusion_model.{target}.lora_B.weight" in actual
        ],
        "ranks_found": sorted(ranks),
        "alpha_tensors_found": len(alpha_tensors),
        "alpha_metadata": alpha_metadata,
        "missing_keys_first5": missing[:5],
        "unexpected_keys_first5": unexpected[:5],
        "shape_errors_first5": shape_errors[:5],
        "loader_scale_assumption": f"alpha=rank={RANK}; strength is applied by the loader",
        "scale_evidence": (
            "No alpha tensor/metadata found; checkpoint structure does not independently prove training alpha."
            if not alpha_tensors and not alpha_metadata else
            "Alpha/rank metadata exists; compare it with the loader's fixed alpha=rank assumption."
        ),
        "note": "Header, tensor shapes, and metadata only; no tensor values are loaded."
    }, separators=(",", ":"), default=list), flush=True)


if __name__ == "__main__":
    run_mystic_v5_audit()
