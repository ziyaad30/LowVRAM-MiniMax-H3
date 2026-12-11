"""Inspect the pruned ComfyUI conversion of Larry's H3 Turbo LoRA.

Run with PyCharm. Header/shape-only inspection: tensor payloads are not loaded.
This is separate from test_larry_lora.py and does not touch application loaders.
"""
from __future__ import annotations

import re
from pathlib import Path

from safetensors import safe_open


LORA_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"
)

HIDDEN = 5376
INNER = 7168
FFN = 14336
BLOCKS = 50
TOKEN_REFINER_BLOCKS = 2

TARGETS = {
    "attn.qkv_proj": (HIDDEN, INNER * 3),
    "attn.out_proj": (INNER, HIDDEN),
    "mlp.fc1": (HIDDEN, FFN * 2),
    "mlp.fc2": (FFN, HIDDEN),
}

# The published ComfyUI conversion uses diffusion_model.* names.
PAIR_RE = re.compile(
    r"^(?P<prefix>(?:diffusion_model\.)?)"
    r"(?P<scope>blocks|token_refiner\.blocks)\."
    r"(?P<index>\d+)\."
    r"(?P<target>.+)\.lora_(?P<part>A|B)\.weight$"
)


def main() -> int:
    path = LORA_PATH.expanduser()
    if not path.is_file():
        print("[LARRY PRUNED TEST] FILE_NOT_FOUND")
        print(f"[LARRY PRUNED TEST] expected={path}")
        return 2

    print(
        f"[LARRY PRUNED TEST] file={path.name} "
        f"size={path.stat().st_size / (1024 ** 3):.2f} GiB"
    )

    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            key_set = set(keys)
            pairs: dict[tuple[str, int, str], dict[str, str]] = {}
            prefixes: set[str] = set()
            alpha_count = 0
            unmatched = []

            for key in keys:
                m = PAIR_RE.match(key)
                if not m:
                    if "lora_" in key.lower():
                        unmatched.append(key)
                    continue
                g = m.groupdict()
                prefixes.add(g["prefix"] or "<root>")
                ident = (g["scope"], int(g["index"]), g["target"])
                pairs.setdefault(ident, {})[g["part"]] = key

            required = 0
            missing = []
            bad_shapes = []
            ranks = set()
            for scope, count in (
                ("blocks", BLOCKS),
                ("token_refiner.blocks", TOKEN_REFINER_BLOCKS),
            ):
                for index in range(count):
                    for target, (in_width, out_width) in TARGETS.items():
                        ident = (scope, index, target)
                        pair = pairs.get(ident, {})
                        if set(pair) != {"A", "B"}:
                            missing.append(f"{scope}.{index}.{target}")
                            continue

                        a_key, b_key = pair["A"], pair["B"]
                        a_shape = tuple(f.get_slice(a_key).get_shape())
                        b_shape = tuple(f.get_slice(b_key).get_shape())
                        if len(a_shape) != 2 or a_shape[1] != in_width:
                            bad_shapes.append(f"{a_key}={a_shape}")
                            continue
                        expected_b = (out_width, a_shape[0])
                        if b_shape != expected_b:
                            bad_shapes.append(f"{b_key}={b_shape}, expected={expected_b}")
                            continue
                        ranks.add(a_shape[0])
                        required += 1

                        alpha_key = a_key.rsplit(".lora_A.weight", 1)[0] + ".alpha"
                        if alpha_key in key_set:
                            alpha_count += 1

            extra = [
                (scope, index, target)
                for scope, index, target in pairs
                if target not in TARGETS
                or scope not in ("blocks", "token_refiner.blocks")
                or (scope == "blocks" and index >= BLOCKS)
                or (scope == "token_refiner.blocks" and index >= TOKEN_REFINER_BLOCKS)
            ]
            incomplete = sum(1 for p in pairs.values() if set(p) != {"A", "B"})
            expected = (BLOCKS + TOKEN_REFINER_BLOCKS) * len(TARGETS)

            print(f"[LARRY PRUNED TEST] tensors={len(keys)} projection_pairs={len(pairs)}")
            print(f"[LARRY PRUNED TEST] key_prefixes={','.join(sorted(prefixes)) or 'unrecognized'}")
            print(f"[LARRY PRUNED TEST] required_projection_pairs={required}/{expected}")
            print(f"[LARRY PRUNED TEST] ranks={sorted(ranks)} alpha_tensors={alpha_count}")
            print(f"[LARRY PRUNED TEST] additional_targets={len(extra)} incomplete_pairs={incomplete}")
            print(f"[LARRY PRUNED TEST] unmatched_lora_keys={len(unmatched)}")

            if missing:
                print("[LARRY PRUNED TEST] missing_examples=" + " | ".join(missing[:3]))
            if bad_shapes:
                print("[LARRY PRUNED TEST] shape_errors=" + " | ".join(bad_shapes[:3]))
            if unmatched:
                print("[LARRY PRUNED TEST] key_examples=" + " | ".join(unmatched[:3]))

            if required == expected and not bad_shapes and not incomplete and not extra:
                print("[LARRY PRUNED TEST] RESULT=PRUNED_PROJECTION_COMPATIBLE")
                print("[LARRY PRUNED TEST] Ready for isolated streaming-loader integration test.")
                return 0

            print("[LARRY PRUNED TEST] RESULT=INSPECT_LAYOUT_BEFORE_INTEGRATION")
            return 1

    except Exception as exc:
        print(f"[LARRY PRUNED TEST] ERROR={type(exc).__name__}: {exc}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
