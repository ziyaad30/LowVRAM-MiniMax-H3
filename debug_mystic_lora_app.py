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
<p class="muted">Inspect and exercise Mystic-V5 against the standalone H3 projection shapes. This does not run video generation or modify other apps.</p>
<div class="panel">
<label>Safetensors path<br><input id="path" size="105" value="C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\Mystic-V5.safetensors"></label><br>
<button id="inspect">Inspect file</button><button id="validate">Validate H3 adapter</button>
<p id="status" class="muted">Waiting.</p>
</div>
<div class="panel"><h2>Inspection report</h2><pre id="report">No inspection yet.</pre></div>
<script>
const btn=document.getElementById('inspect'),validateBtn=document.getElementById('validate'),status=document.getElementById('status'),report=document.getElementById('report');
btn.addEventListener('click',async()=>{
 btn.disabled=true;status.textContent='Reading safetensors metadata and tensor headers…';report.textContent='Working…';
 try{
  const r=await fetch('/api/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:document.getElementById('path').value})});
  const d=await r.json();report.textContent=JSON.stringify(d,null,2);status.textContent=r.ok?'Inspection complete.':'Inspection failed.';
 }catch(e){status.textContent='Request failed';report.textContent=String(e);}
 finally{btn.disabled=false;}
});
validateBtn.addEventListener('click',async()=>{
 validateBtn.disabled=true;status.textContent='Validating all 50 blocks and exercising LoRA projections one block at a time…';report.textContent='Working…';
 try{
  const r=await fetch('/api/validate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:document.getElementById('path').value})});
  const d=await r.json();report.textContent=JSON.stringify(d,null,2);status.textContent=r.ok?'H3 adapter validation complete.':'Validation failed.';
 }catch(e){status.textContent='Request failed';report.textContent=String(e);}
 finally{validateBtn.disabled=false;}
});
</script></body></html>"""


def _inspect(path: Path) -> dict:
    import re

    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Expected a .safetensors file.")

    block_ids = set()
    module_counts = Counter()
    dtype_counts = Counter()
    factor_counts = Counter()
    shape_examples = {}
    rank_values = set()
    standalone_keys = []
    alpha_values = set()
    metadata = {}

    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        if not keys:
            raise ValueError("The safetensors file contains no tensors.")

        for key in keys:
            view = f.get_slice(key)
            shape = tuple(int(x) for x in view.get_shape())
            dtype = str(view.get_dtype())
            dtype_counts[dtype] += 1
            lower = key.lower()

            parts = key.split(".")
            if "blocks" in parts:
                block_pos = parts.index("blocks")
                if block_pos + 1 < len(parts) and parts[block_pos + 1].isdigit():
                    block_ids.add(int(parts[block_pos + 1]))
                    if block_pos + 2 < len(parts):
                        module = ".".join(parts[block_pos + 2:-2])
                        module_counts[module] += 1
                        examples = shape_examples.setdefault(module, [])
                        if shape not in examples and len(examples) < 3:
                            examples.append(list(shape))
                else:
                    standalone_keys.append({"key": key, "shape": list(shape), "dtype": dtype})
            else:
                standalone_keys.append({"key": key, "shape": list(shape), "dtype": dtype})

            if "lora_a" in lower or "lora_down" in lower:
                factor_counts["A/down"] += 1
                if len(shape) == 2:
                    rank_values.add(shape[0])
            elif "lora_b" in lower or "lora_up" in lower:
                factor_counts["B/up"] += 1
            elif "alpha" in lower:
                factor_counts["alpha"] += 1
                try:
                    alpha_values.add(float(f.get_tensor(key).float().item()))
                except Exception:
                    alpha_values.add("non_scalar_or_unreadable")

        raw_metadata = f.metadata() or {}
        # Training metadata is user-supplied and not a reliable architecture signal.
        metadata = {
            "metadata_fields_present": len(raw_metadata),
            "modelspec_architecture": raw_metadata.get("modelspec.architecture"),
            "modelspec_title": raw_metadata.get("modelspec.title"),
        }

    return {
        "status": "structure_inspected_only",
        "file": path.name,
        "size_gib": round(path.stat().st_size / (1024 ** 3), 3),
        "tensor_count": sum(dtype_counts.values()),
        "dtype_counts": dict(dtype_counts),
        "lora_factor_counts": dict(factor_counts),
        "rank_values_from_A_shapes": sorted(rank_values),
        "block_coverage": {
            "unique_block_count": len(block_ids),
            "first_block": min(block_ids) if block_ids else None,
            "last_block": max(block_ids) if block_ids else None,
            "missing_block_ids_in_range": (
                sorted(set(range(min(block_ids), max(block_ids) + 1)) - block_ids)
                if block_ids else []
            ),
        },
        "module_tensor_counts": dict(module_counts),
        "representative_shapes_by_module": shape_examples,
        "non_block_tensors": standalone_keys[:12],
        "non_block_tensor_count": len(standalone_keys),
        "metadata": metadata,
        "important_limit": (
            "This is a compact structural inspection only. It does not prove "
            "MiniMax-H3 compatibility or that the adapter has been applied."
        ),
    }


def _validate_h3(path: Path) -> dict:
    import torch
    from engine.h3_mystic_lora import MysticV5LoRA
    from engine.h3_lora import HIDDEN, ATTENTION, FFN

    adapter = MysticV5LoRA(path, strength=1.0)
    device = torch.device("cpu")
    block_results = []
    for index in range(50):
        block = adapter.load_block("blocks", index, device)
        x_hidden = torch.randn(2, HIDDEN, dtype=torch.float32)
        x_attention = torch.randn(2, ATTENTION, dtype=torch.float32)
        x_ffn = torch.randn(2, FFN, dtype=torch.float32)
        qkv = torch.zeros(2, ATTENTION * 3)
        out = torch.zeros(2, HIDDEN)
        fc1 = torch.zeros(2, FFN * 2)
        fc2 = torch.zeros(2, HIDDEN)
        block.add_qkv(x_hidden, qkv)
        block.add_linear("out_proj", x_attention, out)
        block.add_linear("fc1", x_hidden, fc1)
        block.add_linear("fc2", x_ffn, fc2)
        tensors = (qkv, out, fc1, fc2)
        if not all(torch.isfinite(t).all().item() for t in tensors):
            raise FloatingPointError(f"Non-finite projection result in block {index}")
        block_results.append(index)
        del block, x_hidden, x_attention, x_ffn, qkv, out, fc1, fc2

    audio_patch = adapter.load_global("audio_patch_proj", device)
    audio_out = adapter.load_global("final_layer.audio_out", device)
    patch_input = torch.randn(3, 32)
    patch_result = torch.zeros(3, HIDDEN)
    audio_patch.add(patch_input, patch_result)
    head_input = torch.randn(3, HIDDEN)
    head_result = torch.zeros(3, 32)
    audio_out.add(head_input, head_result)
    if not torch.isfinite(patch_result).all() or not torch.isfinite(head_result).all():
        raise FloatingPointError("Non-finite global audio projection result")

    return {
        "status": "h3_shapes_and_lora_math_passed",
        "file": path.name,
        "validated_tensor_count": adapter.tensor_count,
        "transformer_blocks_exercised": len(block_results),
        "block_range": [block_results[0], block_results[-1]],
        "targets_per_block": 4,
        "global_audio_targets_exercised": {
            "audio_patch_proj": {"input": [3, 32], "output": list(patch_result.shape)},
            "final_layer.audio_out": {"input": [3, HIDDEN], "output": list(head_result.shape)},
        },
        "rank": 16,
        "alpha_assumption": "alpha=rank=16 (scale 1.0); no alpha tensors; untrusted metadata ignored",
        "strength": 1.0,
        "gate_value_order": "checkpoint order preserved; no unverified permutation",
        "important_limit": "This proves tensor loading, H3 shape compatibility and finite LoRA math on synthetic inputs. It does not prove perceptual quality or validate against a generated video.",
    }


@app.post("/api/validate")
def validate():
    try:
        data = request.get_json(silent=True) or {}
        raw = str(data.get("path", "")).strip()
        path = Path(raw).expanduser() if raw else DEFAULT_LORA
        if not path.is_absolute():
            path = (Path(__file__).resolve().parent / path).resolve()
        return jsonify(_validate_h3(path))
    except Exception as exc:
        return jsonify({
            "status": "validation_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }), 400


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
