"""REF2VA Mystic V5 LoRA checkpoint inspection app.

Run: python debug_test_ref2va_mystic_lora_app.py
Open: http://127.0.0.1:7871

Metadata-only: reads safetensors keys and tensor shapes. It does not load tensor
payloads, CUDA, the H3 model, or modify files.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template_string
from safetensors import safe_open

LORA_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras"
    r"\Mystic-V5-ref2va.safetensors"
)
A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
TARGETS = {"attn.out_proj", "attn.qkv_proj", "mlp.fc1", "mlp.fc2"}
app = Flask(__name__)

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 REF2VA Mystic V5 LoRA inspection</title>
<style>
:root{color-scheme:dark;--bg:#080b11;--panel:#111824;--line:#283448;--fg:#eaf0f8;--muted:#91a0b5;--accent:#e76eb4}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 Segoe UI,Arial,sans-serif}
main{max-width:900px;margin:36px auto;padding:0 18px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px}
h1{font-size:20px;margin:0 0 5px}.muted{color:var(--muted);font-size:12px}button{margin-top:16px;background:var(--accent);color:#260d1d;border:0;border-radius:8px;padding:11px 16px;font-weight:800;cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#080d14;border:1px solid var(--line);border-radius:9px;padding:14px;margin-top:16px;max-height:65vh;overflow:auto;font:12px/1.5 Consolas,monospace}
</style></head><body><main><section class="panel">
<h1>REF2VA Mystic V5 LoRA · checkpoint inspection</h1>
<div class="muted">Header and tensor-shape inspection only. No tensor payload loading, CUDA allocation, or model generation.</div>
<div class="muted" style="margin-top:10px">{{ path }}</div>
<button id="run">INSPECT CHECKPOINT</button><span class="muted" id="status" style="margin-left:12px">Ready</span>
<pre id="out">Press INSPECT CHECKPOINT.</pre>
</section></main>
<script>
document.getElementById('run').onclick=async()=>{
 const b=document.getElementById('run'),s=document.getElementById('status'),o=document.getElementById('out');
 b.disabled=true;s.textContent='Reading safetensors index…';o.textContent='';
 try{const r=await fetch('/api/inspect',{method:'POST'});const j=await r.json();o.textContent=JSON.stringify(j,null,2);s.textContent=j.status||'Complete'}
 catch(e){s.textContent='Failed';o.textContent=String(e)}
 finally{b.disabled=false}
};
</script></body></html>"""

def inspect_checkpoint() -> dict:
    started = time.perf_counter()
    if not LORA_PATH.is_file():
        raise FileNotFoundError(f"LoRA file not found: {LORA_PATH}")

    with safe_open(str(LORA_PATH), framework="pt", device="cpu") as checkpoint:
        keys = list(checkpoint.keys())
        metadata = checkpoint.metadata() or {}
        a_keys = [key for key in keys if key.endswith(A_SUFFIX)]
        b_keys = [key for key in keys if key.endswith(B_SUFFIX)]
        a_bases = {key[:-len(A_SUFFIX)] for key in a_keys}
        b_bases = {key[:-len(B_SUFFIX)] for key in b_keys}
        missing_b = sorted(a_bases - b_bases)
        missing_a = sorted(b_bases - a_bases)
        ranks, targets, scopes = Counter(), Counter(), Counter()
        shape_errors, shape_samples = [], []

        for base in sorted(a_bases & b_bases):
            a_name, b_name = base + A_SUFFIX, base + B_SUFFIX
            a_shape = tuple(checkpoint.get_slice(a_name).get_shape())
            b_shape = tuple(checkpoint.get_slice(b_name).get_shape())
            target = next((name for name in TARGETS if base.endswith("." + name)), "unknown")
            targets[target] += 1
            if len(a_shape) == 2 and len(b_shape) == 2:
                ranks[a_shape[0]] += 1
                if a_shape[0] != b_shape[1]:
                    shape_errors.append({"base": base, "A": a_shape, "B": b_shape, "error": "rank mismatch"})
            else:
                shape_errors.append({"base": base, "A": a_shape, "B": b_shape, "error": "factors must be matrices"})
            if len(shape_samples) < 12:
                shape_samples.append({"base": base, "A": a_shape, "B": b_shape})
            if base.startswith("diffusion_model.blocks."):
                scopes["transformer_blocks"] += 1
            elif base.startswith("diffusion_model.token_refiner.blocks."):
                scopes["token_refiner_blocks"] += 1
            else:
                scopes["other"] += 1

        non_lora = [key for key in keys if not key.endswith((A_SUFFIX, B_SUFFIX)) and not key.endswith(".alpha")]
        block_ids = sorted({
            int(key[len("diffusion_model.blocks."):].split(".", 1)[0])
            for key in a_keys if key.startswith("diffusion_model.blocks.")
            and key[len("diffusion_model.blocks."):].split(".", 1)[0].isdigit()
        })
        refiner_ids = sorted({
            int(key[len("diffusion_model.token_refiner.blocks."):].split(".", 1)[0])
            for key in a_keys if key.startswith("diffusion_model.token_refiner.blocks.")
            and key[len("diffusion_model.token_refiner.blocks."):].split(".", 1)[0].isdigit()
        })
        # base_model records the conversion/training source metadata. It is not
        # a compatibility verdict; REF2VA use is validated by the actual target
        # tensor layout and, ultimately, a generation test.
        compatibility_warnings = []
        inventory_ok = bool(
            a_keys and b_keys and not missing_a and not missing_b and not shape_errors
            and "unknown" not in targets and set(targets) == TARGETS
            and block_ids == list(range(50)) and refiner_ids == [0, 1]
            and scopes.get("transformer_blocks", 0) == 200
            and scopes.get("token_refiner_blocks", 0) == 8
        )
        return {
            "status": "PASS" if inventory_ok else "INSPECTED_WITH_WARNINGS",
            "file": str(LORA_PATH),
            "file_size_gib": round(LORA_PATH.stat().st_size / (1024 ** 3), 3),
            "metadata": metadata,
            "compatibility_warnings": compatibility_warnings,
            "key_format": "Detected from tensor suffixes; expected ComfyUI generic LoRA (.lora_A.weight / .lora_B.weight)",
            "tensor_count": len(keys),
            "lora_A_count": len(a_keys),
            "lora_B_count": len(b_keys),
            "paired_targets": len(a_bases & b_bases),
            "missing_A_pairs": missing_a[:8],
            "missing_B_pairs": missing_b[:8],
            "rank_distribution": dict(ranks),
            "target_distribution": dict(targets),
            "scope_distribution": dict(scopes),
            "transformer_block_count": len(block_ids),
            "transformer_block_range": [block_ids[0], block_ids[-1]] if block_ids else [],
            "token_refiner_block_count": len(refiner_ids),
            "token_refiner_block_range": [refiner_ids[0], refiner_ids[-1]] if refiner_ids else [],
            "alpha_tensor_count": sum(key.endswith(".alpha") for key in keys),
            "shape_errors_count": len(shape_errors),
            "shape_errors_sample": shape_errors[:8],
            "shape_samples": shape_samples,
            "non_lora_key_count": len(non_lora),
            "non_lora_key_sample": non_lora[:12],
            "key_sample": keys[:12],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "note": "Tensor values are not loaded or scanned; this is an inventory/shape preflight only. base_model metadata is retained as provenance, not treated as a compatibility verdict.",
        }

@app.get("/")
def index():
    return render_template_string(PAGE, path=str(LORA_PATH))

@app.post("/api/inspect")
def api_inspect():
    try:
        return jsonify(inspect_checkpoint())
    except Exception as exc:
        return jsonify({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7871, threaded=True)
