"""Standalone Mystic-V5 LoRA inspection tool.

Run: python debug_mystic_lora_app.py
This first-stage test inspects the local safetensors file only. It does not
modify the production app, load the transformer, or apply the adapter.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request
from safetensors import safe_open

DEFAULT_LORA = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Mystic-V5.safetensors"
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax-H3 · Mystic-V5 LoRA inspection</title>
<style>
body{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:26px auto;padding:0 18px;max-width:1050px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:18px;margin:15px 0}
input,button{margin:6px 4px;padding:9px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}
button{background:#7c9cff;color:#10151d;border:0;font-weight:700;cursor:pointer;padding:11px 18px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}
.muted{color:#9aabc0}
</style></head><body>
<h1>MiniMax-H3 · Mystic-V5 LoRA inspection</h1>
<p class="muted">Stage 1 only: inspect the local safetensors structure before writing any loader or applying it. No generation and no changes to other apps.</p>
<div class="panel">
<label>Safetensors path<br><input id="path" size="105" value="C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\Mystic-V5.safetensors"></label><br>
<button id="inspect">Inspect file</button>
<p id="status" class="muted">Waiting.</p>
</div>
<div class="panel"><h2>Inspection report</h2><pre id="report">No inspection yet.</pre></div>
<script>
const btn=document.getElementById('inspect'),status=document.getElementById('status'),report=document.getElementById('report');
btn.addEventListener('click',async()=>{
 btn.disabled=true;status.textContent='Reading safetensors metadata and tensor headers…';report.textContent='Working…';
 try{
  const r=await fetch('/api/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:document.getElementById('path').value})});
  const d=await r.json();report.textContent=JSON.stringify(d,null,2);status.textContent=r.ok?'Inspection complete.':'Inspection failed.';
 }catch(e){status.textContent='Request failed';report.textContent=String(e);}
 finally{btn.disabled=false;}
});
</script></body></html>"""


def _inspect(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")

    suffix = path.suffix.lower()
    if suffix != ".safetensors":
        raise ValueError("Expected a .safetensors file.")

    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        if not keys:
            raise ValueError("The safetensors file contains no tensors.")

        shapes = {}
        dtypes = Counter()
        dimensions = Counter()
        roots = Counter()
        sample = []
        factor_pairs = Counter()
        for key in keys:
            view = f.get_slice(key)
            shape = tuple(int(x) for x in view.get_shape())
            dtype = str(view.get_dtype())
            shapes[key] = shape
            dtypes[dtype] += 1
            dimensions[str(len(shape)) + "D"] += 1
            roots[key.split(".", 1)[0]] += 1
            lower = key.lower()
            if "lora_a" in lower or "lora_down" in lower:
                factor_pairs["down_or_A"] += 1
            elif "lora_b" in lower or "lora_up" in lower:
                factor_pairs["up_or_B"] += 1
            elif "alpha" in lower:
                factor_pairs["alpha"] += 1
            if len(sample) < 100:
                sample.append({"key": key, "shape": shape, "dtype": dtype})

        metadata = f.metadata() or {}
        metadata = {str(k): str(v)[:2000] for k, v in metadata.items()}

    names = "\n".join(keys).lower()
    signatures = {
        "contains_lora_A_or_down": ("lora_a" in names or "lora_down" in names),
        "contains_lora_B_or_up": ("lora_b" in names or "lora_up" in names),
        "contains_diffusion_model_prefix": ("diffusion_model." in names),
        "contains_transformer_prefix": ("transformer." in names),
        "contains_double_blocks": ("double_blocks." in names),
        "contains_single_blocks": ("single_blocks." in names),
        "contains_adapter_or_lora_prefix": ("lora_" in names or "adapter" in names),
    }

    return {
        "status": "file_readable_structure_inspected_only",
        "file": path.name,
        "absolute_path": str(path),
        "size_gib": round(path.stat().st_size / (1024 ** 3), 3),
        "tensor_count": len(keys),
        "dtype_counts": dict(dtypes),
        "dimension_counts": dict(dimensions),
        "root_prefix_counts": dict(roots.most_common(30)),
        "lora_factor_key_counts": dict(factor_pairs),
        "architecture_key_signatures": signatures,
        "metadata": metadata,
        "tensor_headers_sample_first_100": sample,
        "all_tensor_names": keys,
        "important_limit": (
            "This confirms the file can be read and reports its structure. "
            "It does NOT yet prove MiniMax-H3 compatibility, correct tensor "
            "mapping, alpha scaling, or successful application."
        ),
    }


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/inspect")
def inspect():
    try:
        data = request.get_json(silent=True) or {}
        raw = str(data.get("path", "")).strip()
        path = Path(raw).expanduser() if raw else DEFAULT_LORA
        if not path.is_absolute():
            path = (Path(__file__).resolve().parent / path).resolve()
        return jsonify(_inspect(path))
    except Exception as exc:
        return jsonify({
            "status": "inspection_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }), 400


if __name__ == "__main__":
    print(f"Mystic-V5 inspection app: http://127.0.0.1:7864", flush=True)
    app.run(host="127.0.0.1", port=7864, debug=False, threaded=True)
