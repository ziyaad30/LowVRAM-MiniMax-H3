"""Inspect Larryvrh's original MiniMax-H3 Turbo LoRA without loading it into RAM/GPU.

Run with the PyCharm Run button from any working directory.
The default path matches the existing models\loras location.

This is a diagnostic only: it does not modify the active Turbo loader, model,
checkpoint, or application. It reads safetensors headers/shapes via get_slice().
"""
from __future__ import annotations

import re
from pathlib import Path

from safetensors import safe_open


# Point this at the original Larry v4 EMA file.
LARRY_LORA_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_turbo_v4_step600_ema.safetensors"
)

HIDDEN = 5376
INNER = 7168
FFN = 14336
BLOCKS = 50
TOKEN_REFINER_BLOCKS = 2

# target: (LoRA A input width, LoRA B output width)
TARGETS = {
    "attn.qkv_proj": (HIDDEN, INNER * 3),
    "attn.out_proj": (INNER, HIDDEN),
    "mlp.fc1": (HIDDEN, FFN * 2),
    "mlp.fc2": (FFN, HIDDEN),
}

PAIR_RE = re.compile(
    r"^(?P<prefix>(?:diffusion_model\.)?)"
    r"(?P<scope>blocks|token_refiner\.blocks)\."
    r"(?P<index>\d+)\."
    r"(?P<target>.+)\.lora_(?P<part>A|B)\.weight$"
)


def main() -> int:
    path = LARRY_LORA_PATH.expanduser()
    if not path.is_file():
        print("[LARRY TEST] FILE_NOT_FOUND")
        print(f"[LARRY TEST] Set LARRY_LORA_PATH to the downloaded file: {path}")
        return 2

    size_gib = path.stat().st_size / (1024 ** 3)
    print(f"[LARRY TEST] file={path.name} size={size_gib:.2f} GiB")

    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            key_set = set(keys)
            metadata = f.metadata() or {}

            prefixes = set()
            pairs: dict[tuple[str, int, str], dict[str, str]] = {}
            alpha_keys = set()
            adaln_keys = []
            other_targets = set()

            for key in keys:
                match = PAIR_RE.match(key)
                if match:
                    g = match.groupdict()
                    scope = g["scope"]
                    index = int(g["index"])
                    target = g["target"]
                    prefixes.add(g["prefix"])
                    pairs.setdefault((scope, index, target), {})[g["part"]] = key
                    continue

                if ".alpha" in key or key.endswith(".lora_alpha"):
                    alpha_keys.add(key)
                if "adaln_proj" in key or "time_embed" in key:
                    adaln_keys.append(key)

            required = []
            missing = []
            bad_shapes = []
            ranks = set()
            alpha_present = 0
            for scope, count in (("blocks", BLOCKS),
                                 ("token_refiner.blocks", TOKEN_REFINER_BLOCKS)):
                for index in range(count):
                    for target, (input_width, output_width) in TARGETS.items():
                        identity = (scope, index, target)
                        pair = pairs.get(identity, {})
                        if "A" not in pair or "B" not in pair:
                            missing.append(f"{scope}.{index}.{target}")
                            continue

                        a_key, b_key = pair["A"], pair["B"]
                        a_shape = tuple(f.get_slice(a_key).get_shape())
                        b_shape = tuple(f.get_slice(b_key).get_shape())
                        if len(a_shape) != 2 or a_shape[1] != input_width:
                            bad_shapes.append(
                                f"{scope}.{index}.{target}.A={a_shape}, expected [rank,{input_width}]"
                            )
                            continue
                        expected_b = (output_width, a_shape[0])
                        if len(b_shape) != 2 or b_shape != expected_b:
                            bad_shapes.append(
                                f"{scope}.{index}.{target}.B={b_shape}, expected {expected_b}"
                            )
                            continue
                        ranks.add(a_shape[0])
                        required.append(identity)

                        alpha_key = a_key.rsplit(".lora_A.weight", 1)[0] + ".alpha"
                        if alpha_key in key_set:
                            alpha_shape = tuple(f.get_slice(alpha_key).get_shape())
                            if alpha_shape != ():
                                bad_shapes.append(f"{alpha_key} has non-scalar shape {alpha_shape}")
                            else:
                                alpha_present += 1

            expected_count = (BLOCKS + TOKEN_REFINER_BLOCKS) * len(TARGETS)
            extra_pairs = [
                f"{scope}.{index}.{target}"
                for scope, index, target in pairs
                if target not in TARGETS
                or (scope == "blocks" and index >= BLOCKS)
                or (scope == "token_refiner.blocks" and index >= TOKEN_REFINER_BLOCKS)
                or scope not in ("blocks", "token_refiner.blocks")
            ]
            adaln_extra_pairs = [p for p in extra_pairs if "adaln_proj" in p or "time_embed" in p]
            unsupported_extra_pairs = [p for p in extra_pairs if p not in adaln_extra_pairs]
            incomplete_pairs = sum(
                1 for pair in pairs.values()
                if set(pair) != {"A", "B"}
            )

            print(f"[LARRY TEST] tensors={len(keys)} projection_pairs={len(pairs)}")
            print(f"[LARRY TEST] key_prefixes={','.join(sorted(prefixes)) or 'unrecognized'}")
            print(f"[LARRY TEST] required_projection_pairs={len(required)}/{expected_count}")
            print(f"[LARRY TEST] ranks={sorted(ranks)} alpha_tensors={alpha_present}")
            print(f"[LARRY TEST] adaln_or_time_embedding_tensors={len(adaln_keys)}")
            print(f"[LARRY TEST] additional_targets={len(extra_pairs)} adaln_pairs={len(adaln_extra_pairs)} other_extra_pairs={len(unsupported_extra_pairs)} incomplete_pairs={incomplete_pairs}")

            # Larry's published files use alpha=rank when alpha tensors are absent.
            if not alpha_keys:
                print("[LARRY TEST] alpha_policy=rank (per Larry model card)")
            elif alpha_present != len(required):
                print("[LARRY TEST] alpha_policy=mixed_or_nonstandard; inspect before integration")
            else:
                print("[LARRY TEST] alpha_policy=explicit_scalar_per_projection")

            print(f"[LARRY TEST] metadata_fields={','.join(sorted(metadata)) or 'none'}")

            if missing:
                print("[LARRY TEST] missing_examples=" + " | ".join(missing[:4]))
            if bad_shapes:
                print("[LARRY TEST] shape_errors=" + " | ".join(bad_shapes[:4]))
            if unsupported_extra_pairs:
                print("[LARRY TEST] unsupported_target_examples=" + " | ".join(unsupported_extra_pairs[:4]))

            if (len(required) == expected_count and not bad_shapes
                    and not incomplete_pairs and not unsupported_extra_pairs):
                print("[LARRY TEST] RESULT=PROJECTION_CORE_COMPATIBLE")
                print("[LARRY TEST] AdaLN extras are outside the current pruned GGUF adapter path.")
                print("[LARRY TEST] Next: add a separate streaming Larry adapter; keep ComfyUI loader unchanged.")
                return 0

            print("[LARRY TEST] RESULT=NOT_YET_COMPATIBLE")
            print("[LARRY TEST] No application files or model weights were changed.")
            return 1

    except Exception as exc:
        print(f"[LARRY TEST] ERROR={type(exc).__name__}: {exc}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
