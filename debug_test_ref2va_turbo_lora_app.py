"""REF2VA Turbo LoRA checkpoint inspection app.

Run: python debug_test_ref2va_turbo_lora_app.py
Open: http://127.0.0.1:7870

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
    r"\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
)
A_SUFFIX = ".lora_A.default.weight"
B_SUFFIX = ".lora_B.default.weight"
TARGET_SHAPES = {
    "attn.to_q": (5376, 7168),
    "attn.to_k": (5376, 7168),
    "attn.to_v": (5376, 7168),
    "attn.to_out.0": (7168, 5376),
    "ff.net.0.proj": (5376, 28672),
    "ff.net.2": (14336, 5376),
}
app = Flask(__name__)

PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 REF2VA Turbo LoRA inspection</title>
<style>
:root{color-scheme:dark;--bg:#080b11;--panel:#111824;--line:#283448;--fg:#eaf0f8;--muted:#91a0b5;--accent:#e76eb4}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 Segoe UI,Arial,sans-serif}
main{max-width:900px;margin:36px auto;padding:0 18px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:20px}
h1{font-size:20px;margin:0 0 5px}.muted{color:var(--muted);font-size:12px}button{margin-top:16px;background:var(--accent);color:#260d1d;border:0;border-radius:8px;padding:11px 16px;font-weight:800;cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#080d14;border:1px solid var(--line);border-radius:9px;padding:14px;margin-top:16px;max-height:65vh;overflow:auto;font:12px/1.5 Consolas,monospace}
</style></head><body><main><section class="panel">
<h1>REF2VA Turbo LoRA · checkpoint inspection</h1>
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
            target = next((name for name in TARGET_SHAPES if base.endswith("." + name)), "unknown")
            targets[target] += 1
            if len(a_shape) == 2 and len(b_shape) == 2:
                ranks[a_shape[0]] += 1
                if a_shape[0] != b_shape[1]:
                    shape_errors.append({"base": base, "A": a_shape, "B": b_shape, "error": "rank mismatch"})
                expected = TARGET_SHAPES.get(target)
                if expected and (a_shape[1] != expected[0] or b_shape[0] != expected[1]):
                    shape_errors.append({"base": base, "A": a_shape, "B": b_shape, "expected_input_output": expected})
            else:
                shape_errors.append({"base": base, "A": a_shape, "B": b_shape, "error": "factors must be matrices"})
            if len(shape_samples) < 8:
                shape_samples.append({"base": base, "A": a_shape, "B": b_shape})
            if "token_refiner" in base:
                scopes["token_refiner"] += 1
            elif "transformer_blocks" in base:
                scopes["transformer_blocks"] += 1
            else:
                scopes["other"] += 1

        non_lora = [key for key in keys if not key.endswith((A_SUFFIX, B_SUFFIX)) and not key.endswith(".alpha")]
        return {
            "status": "PASS" if a_keys and b_keys and not missing_a and not missing_b and not shape_errors and "unknown" not in targets and set(targets) == set(TARGET_SHAPES) else "INSPECTED_WITH_WARNINGS",
            "file": str(LORA_PATH),
            "file_size_gib": round(LORA_PATH.stat().st_size / (1024 ** 3), 3),
            "metadata": metadata,
            "tensor_count": len(keys),
            "lora_A_count": len(a_keys),
            "lora_B_count": len(b_keys),
            "paired_targets": len(a_bases & b_bases),
            "missing_A_pairs": missing_a[:8],
            "missing_B_pairs": missing_b[:8],
            "rank_distribution": dict(ranks),
            "target_distribution": dict(targets),
            "scope_distribution": dict(scopes),
            "shape_errors_count": len(shape_errors),
            "shape_errors_sample": shape_errors[:8],
            "shape_samples": shape_samples,
            "non_lora_key_count": len(non_lora),
            "non_lora_key_sample": non_lora[:12],
            "key_sample": keys[:12],
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "note": "Tensor values are not loaded or scanned; this is an inventory/shape preflight only.",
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
    app.run(host="127.0.0.1", port=7870, threaded=True)
