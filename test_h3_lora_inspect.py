"""Compact, model-agnostic structural inspection for MiniMax-H3 LoRA files.

Run with PyCharm. Reads safetensors headers/shapes only: no full tensor loading,
CUDA use, model loading, or writes. Use this before adding a new adapter loader.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from safetensors import safe_open

LORA_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Majestic_V3.2_B.safetensors"
)

FACTOR_RE = re.compile(
    r"(?P<base>.+?)\.(?P<kind>lora_A|lora_B|lora_down|lora_up)\.weight$",
    re.IGNORECASE,
)


def main() -> int:
    path = LORA_PATH.expanduser()
    if not path.is_file():
        print(f"[H3 LORA INSPECT] FILE_NOT_FOUND={path}")
        return 2

    print(
        f"[H3 LORA INSPECT] file={path.name} "
        f"size={path.stat().st_size / (1024 ** 3):.2f} GiB"
    )

    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            if not keys:
                print("[H3 LORA INSPECT] RESULT=EMPTY_FILE")
                return 1

            dtypes = Counter()
            factor_kinds = Counter()
            bases: dict[str, set[str]] = {}
            ranks = set()
            modules = Counter()
            examples = []
            alpha_count = 0
            other_keys = []

            for key in keys:
                view = f.get_slice(key)
                shape = tuple(int(v) for v in view.get_shape())
                dtypes[str(view.get_dtype())] += 1
                match = FACTOR_RE.match(key)
                if match:
                    base = match.group("base")
                    kind = match.group("kind").lower()
                    factor_kinds[kind] += 1
                    bases.setdefault(base, set()).add(kind)
                    if kind in ("lora_a", "lora_down") and len(shape) == 2:
                        ranks.add(shape[0])
                    module = base.rsplit(".", 1)[-1]
                    modules[module] += 1
                    if len(examples) < 8:
                        examples.append(f"{key}={shape}")
                elif "alpha" in key.lower():
                    alpha_count += 1
                    other_keys.append(key)
                else:
                    other_keys.append(key)

            complete = sum(
                1 for kinds in bases.values()
                if ({"lora_a", "lora_b"} <= kinds)
                or ({"lora_down", "lora_up"} <= kinds)
            )
            incomplete = len(bases) - complete
            prefixes = Counter()
            for key in keys:
                prefixes[key.split(".", 1)[0]] += 1

            print(f"[H3 LORA INSPECT] tensors={len(keys)} factor_bases={len(bases)} complete_pairs={complete} incomplete={incomplete}")
            print(f"[H3 LORA INSPECT] factor_keys={dict(factor_kinds)} ranks={sorted(ranks)} alpha_tensors={alpha_count}")
            print(f"[H3 LORA INSPECT] dtypes={dict(dtypes)}")
            print(f"[H3 LORA INSPECT] root_prefixes={dict(prefixes.most_common(8))}")
            print(f"[H3 LORA INSPECT] module_names={dict(modules.most_common(12))}")
            for item in examples[:6]:
                print(f"[H3 LORA INSPECT] example={item}")
            if other_keys:
                print(f"[H3 LORA INSPECT] non_factor_keys={len(other_keys)} examples={other_keys[:4]}")

            metadata = f.metadata() or {}
            print(f"[H3 LORA INSPECT] metadata_fields={','.join(sorted(metadata)) or 'none'}")
            print("[H3 LORA INSPECT] RESULT=INSPECTED_ONLY")
            print("[H3 LORA INSPECT] Compatibility and alpha policy are not inferred from filename/metadata.")

            # CPU-only loader smoke: validates the exact adapter schema, then
            # materializes one transformer block, one refiner block and both
            # global audio adapters. No model, CUDA, generation or disk writes.
            from engine.h3_majestic_lora import MajesticV32LoRA

            loader = MajesticV32LoRA(path, strength=1.0)
            block = loader.load_block("blocks", 0, "cpu")
            refiner = loader.load_block("token_refiner", 0, "cpu")
            audio_patch = loader.load_global("audio_patch_proj", "cpu")
            audio_out = loader.load_global("final_layer.audio_out", "cpu")
            assert len(block.pairs) == 6 and len(refiner.pairs) == 6
            assert audio_patch.a.device.type == "cpu"
            assert audio_out.a.device.type == "cpu"
            print(
                "[H3 LORA INSPECT] CPU_SMOKE=PASS "
                f"transformer_pairs={len(block.pairs)} "
                f"refiner_pairs={len(refiner.pairs)} global_audio=2 "
                f"ranks={loader.ranks} alpha_range={loader.alpha_range}"
            )
            return 0

    except Exception as exc:
        print(f"[H3 LORA INSPECT] ERROR={type(exc).__name__}: {exc}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
