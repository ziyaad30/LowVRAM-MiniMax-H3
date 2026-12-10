"""Read-only GGUF compatibility diagnostic for MiniMax H3 Q4_K.

Run: python debug_gguf_loader_app.py
No model weights are decoded, no generation is run, and no report files are written.
"""
from __future__ import annotations

import threading
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

from management.settings import SETTINGS
from engine.h3_stream_linear import GGUF, TYPE_Q2_K, TYPE_Q3_K

ROOT = Path(__file__).resolve().parent
DEFAULT_Q4_PATH = str(SETTINGS.model_path).replace("Q3_K", "Q4_K")
Q4_K_TYPE = 12
Q4_K_ELEMENTS = 256
Q4_K_BYTES = 144

app = Flask(__name__)
_lock = threading.Lock()
_state = {"status": "idle", "report": "Ready. Select a GGUF and inspect."}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · GGUF loader diagnostic</title>
<style>
*{box-sizing:border-box}body{font:14px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:28px auto;padding:0 16px;max-width:850px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:18px;margin:14px 0}
.muted{color:#9aabc0}input{width:100%;padding:10px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:7px;margin:8px 0 12px}
button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:10px 17px;font-weight:700;cursor:pointer}button:disabled{opacity:.5}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#c8d6e8;line-height:1.55;margin:8px 0 0}
</style></head><body>
<h1>MiniMax H3 · GGUF compatibility</h1>
<p class="muted">Read-only header and tensor-layout check. No generation, weight decoding, or output files.</p>
<div class="panel">
<label for="path">GGUF model path</label>
<input id="path" value="{{ default_path }}">
<button id="inspect">Inspect model</button>
<p class="muted" id="status">Ready.</p>
</div>
<div class="panel"><strong>Diagnostic</strong><pre id="report">Waiting for inspection.</pre></div>
<script>
const btn=document.getElementById('inspect'),status=document.getElementById('status'),report=document.getElementById('report');
btn.onclick=async()=>{
 btn.disabled=true;status.textContent='Reading GGUF header and tensor table…';report.textContent='Working…';
 try{
  const r=await fetch('/api/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:document.getElementById('path').value})});
  const d=await r.json();if(!r.ok)throw Error(d.error||'Inspection failed');
  report.textContent=d.report;status.textContent=d.status;
 }catch(e){status.textContent='FAILED';report.textContent=String(e.message||e);}
 finally{btn.disabled=false;}
};
</script></body></html>"""


def inspect_model(path_text: str) -> str:
    path = Path(path_text.strip()).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Model not found: {path}")

    original_storage_size = GGUF.storage_size

    def diagnostic_storage_size(tensor):
        # Q4_K: GGML type 12, 256 values in each 144-byte block.
        if tensor.ggml_type == Q4_K_TYPE:
            if tensor.elements % Q4_K_ELEMENTS:
                raise ValueError(f"Q4_K tensor is not block-aligned: {tensor.name}")
            return (tensor.elements // Q4_K_ELEMENTS) * Q4_K_BYTES
        return original_storage_size(tensor)

    gguf = None
    try:
        # This temporary override is diagnostic-only. It lets the existing
        # metadata parser validate Q4_K offsets without changing production code.
        GGUF.storage_size = staticmethod(diagnostic_storage_size)
        gguf = GGUF(str(path))
    finally:
        GGUF.storage_size = staticmethod(original_storage_size)

    try:
        counts = {}
        samples = {}
        bad_alignment = []
        matrix_count = 0
        for tensor in gguf.tensors.values():
            kind = int(tensor.ggml_type)
            counts[kind] = counts.get(kind, 0) + 1
            if kind not in samples:
                samples[kind] = (tensor.name, tuple(tensor.dims))
            if len(tensor.dims) == 2:
                matrix_count += 1
                if kind == Q4_K_TYPE and tensor.input_width % Q4_K_ELEMENTS:
                    bad_alignment.append(tensor.name)

        q4_count = counts.get(Q4_K_TYPE, 0)
        q3_count = counts.get(TYPE_Q3_K, 0)
        q2_count = counts.get(TYPE_Q2_K, 0)
        lines = [
            f"FILE: {path.name}",
            f"GGUF: v{gguf.version} | tensors: {gguf.tensor_count} | matrices: {matrix_count}",
            f"TYPE COUNTS: Q4_K={q4_count} | Q3_K={q3_count} | Q2_K={q2_count}",
        ]
        known = {0: "F32", 1: "F16", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 30: "BF16"}
        other = [(k, v) for k, v in sorted(counts.items()) if k not in known]
        if other:
            lines.append("OTHER TYPES: " + ", ".join(f"type {k}={v}" for k, v in other))
        if q4_count:
            name, dims = samples[Q4_K_TYPE]
            lines.append(f"Q4 SAMPLE: {name} {dims}")
            lines.append(f"Q4 BLOCK LAYOUT: 256 values / 144 bytes | {'PASS' if not bad_alignment else 'FAIL alignment'}")
            if bad_alignment:
                lines.append(f"BAD Q4 MATRIX WIDTHS: {len(bad_alignment)}")
            lines.extend([
                "EXISTING LOADER Q4_K: FAIL (type 12 not implemented)",
                "CUDA Q4_K DECODE: FAIL (only Q2_K/Q3_K dispatch exists)",
                "TRITON Q4_K DEQUANT: NOT PRESENT (Triton path is attention only)",
            ])
        else:
            lines.extend([
                f"Q3/Q2 EXISTING TYPES: {'PASS' if q2_count + q3_count else 'not found'}",
                "Q4_K: not found in this model",
            ])
        lines.append("HEADER / TENSOR OFFSETS: PASS")
        lines.append("No tensor weights were decoded or copied.")
        return "\n".join(lines)
    finally:
        gguf.close()


@app.get("/")
def index():
    return render_template_string(PAGE, default_path=DEFAULT_Q4_PATH)


@app.post("/api/inspect")
def api_inspect():
    if not _lock.acquire(blocking=False):
        return jsonify({"error": "Inspection already running."}), 409
    try:
        report = inspect_model((request.get_json(silent=True) or {}).get("path", ""))
        return jsonify({"status": "Inspection complete.", "report": report})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    finally:
        _lock.release()


if __name__ == "__main__":
    print("H3 GGUF diagnostic: http://127.0.0.1:7872", flush=True)
    app.run(host="127.0.0.1", port=7872, debug=False, threaded=True)
