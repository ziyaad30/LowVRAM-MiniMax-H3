"""Launch the isolated MiniMax-H3 prototype beta app.

Run from the repository root:
    python proto_beta_app.py

Uses the existing test UI and pipeline without editing them. Only the sparse
attention function is replaced in this process before the UI starts.
"""
from __future__ import annotations

import os
import re
import uuid
import threading
from pathlib import Path

from PIL import Image
from flask import jsonify, request

import test_app
import engine.h3_sparse_native.attention as attention
from exp_vdn_sparse_attention import sparse_video_attention, smoke_test

WINDOW_RADIUS = 1
EXPERIMENT_STEPS = 4
DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FRAMES = 480, 480, 39
if WINDOW_RADIUS < 0 or EXPERIMENT_STEPS < 1:
    raise ValueError("Window radius must be non-negative and steps must be positive.")
test_app.STEPS = EXPERIMENT_STEPS

# H3 video patch tokens: 4x4 patches over the VAE latent grid (32px per input pixel-grid step).
# The test app's fixed canvas is read from its own constants, not duplicated.
if test_app.WIDTH % 32 or test_app.HEIGHT % 32:
    raise RuntimeError("Experimental frame routing requires dimensions divisible by 16.")
TOKENS_PER_FRAME = (DEFAULT_WIDTH // 32) * (DEFAULT_HEIGHT // 32)
_worker_context = threading.local()


def _tokens_per_frame(width, height):
    if width % 32 or height % 32:
        raise ValueError("Width and height must be multiples of 32.")
    return (width // 32) * (height // 32)


def _experimental_attention(q, k, v, *, video_start, video_budget):
    tpf = getattr(_worker_context, "tokens_per_frame", TOKENS_PER_FRAME)
    return sparse_video_attention(q, k, v, video_start=video_start,
        video_budget=video_budget, tokens_per_frame=tpf, window_radius=WINDOW_RADIUS)


def _experimental_smoke_test():
    result = smoke_test(
        tokens_per_frame=TOKENS_PER_FRAME,
        frames=4, budget=0.5, window_radius=WINDOW_RADIUS,
    )
    print(
        "[EXP VDN] Frame-aware routing preflight PASS | "
        f"tokens_per_frame={TOKENS_PER_FRAME} | window_radius={WINDOW_RADIUS}",
        flush=True,
    )
    return result


attention.sparse_video_attention = _experimental_attention
test_app.smoke_test = _experimental_smoke_test

_original_run_test = test_app._run_test


def _run_test_with_experimental_report(*args, **kwargs):
    _original_run_test(*args, **kwargs)
    with test_app._lock:
        report = test_app._state.get("result")
        if isinstance(report, dict):
            report.setdefault("attention", {})["backend"] = "EXP frame-aware INT8 sparse (local window + endpoint anchors + pooled top-k)"
            report["attention"]["window_radius_latent_frames"] = WINDOW_RADIUS
            report["attention"]["tokens_per_frame"] = getattr(_worker_context, "tokens_per_frame", TOKENS_PER_FRAME)
            test_app._state["stage"] = f"Experimental {getattr(_worker_context, 'steps', EXPERIMENT_STEPS)}-step route test completed"


test_app._run_test = _run_test_with_experimental_report
test_app.PAGE = test_app.PAGE.replace(
    "MiniMax H3 · Q4_K Fixed Sparse Test",
    "MiniMax MiniMax H3 Studio · Proto Beta",
).replace(
    "H3 · Fixed Sparse Q4_K Test",
    "MINIMAX H3 STUDIO · PROTO BETA",
).replace(
    "T2V only · 480",
    "T2V / I2V · configurable canvas, frames and steps",
).replace(
    '<label for="seed">SEED (-1 = RANDOM)</label>',
    '<div class="section-head">FIRST FRAME · I2V <span style="font-weight:500;letter-spacing:0;color:#8799af">Optional · PNG / JPG / WEBP</span></div><input id="i2vImage" type="file" accept="image/png,image/jpeg,image/webp" hidden><div id="imageDrop" class="image-drop"><div id="imageEmpty"><div class="upload-mark">＋</div><b>Choose a first-frame image</b><small>Click to browse · restored after refresh</small></div><div id="imagePreviewWrap" hidden><img id="imagePreview" alt="I2V first frame"><button type="button" id="removeImage" class="icon-button" title="Remove image" aria-label="Remove image">×</button></div></div>\n  <div class="section-head">GENERATION SETTINGS</div><div class="row three"><div><label for="width">WIDTH</label><input id="width" type="number" min="256" max="1024" step="32" value="480"></div><div><label for="height">HEIGHT</label><input id="height" type="number" min="256" max="1024" step="32" value="480"></div><div><label for="frames">FRAMES</label><input id="frames" type="number" min="5" max="243" step="17" value="39"><small class="field-hint">Auto-snaps up to H3-valid counts: 5 + 17 × n</small></div></div><div class="row"><div><label for="steps">DENOISING STEPS</label><input id="steps" type="number" min="1" value="4"></div></div>\n  <label for="seed">SEED (-1 = RANDOM)</label>',
).replace(
    "Euler · 4 steps",
    f"Euler · {EXPERIMENT_STEPS} steps",
)

# Remove the redundant checkpoint / generation / VAE summary cards above PROMPT.
test_app.PAGE = re.sub(r'\s*<div class="metricgrid">.*?</div>\s*(?=<label for="prompt">)', "", test_app.PAGE, count=1, flags=re.S)

test_app.PAGE = test_app.PAGE.replace(
    "const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:$('prompt').value,seed,budget,cudaRowTile,turboPath,turboStrength,mysticPath,mysticStrength})});",
    "const body=new FormData();for(const [k,v] of Object.entries({prompt:$('prompt').value,seed,budget,cudaRowTile,turboPath,turboStrength,mysticPath,mysticStrength,width:Number($('width').value),height:Number($('height').value),frames:Number($('frames').value),steps:Number($('steps').value)}))body.append(k,String(v));if(window.__h3ChosenImage){const ext=({ 'image/png':'.png','image/jpeg':'.jpg','image/webp':'.webp'})[window.__h3ChosenImage.type]||'.png';body.append('image',window.__h3ChosenImage,'first-frame'+ext);}const r=await fetch('/api/run',{method:'POST',body});"
)

test_app.PAGE = test_app.PAGE.replace('<option value="0.15" selected>15% sparse</option>', '<option value="0.15">15% sparse</option>').replace('<option value="0.30">30% sparse</option>', '<option value="0.30" selected>30% sparse</option>');

test_app.PAGE = test_app.PAGE.replace("<b>480 × 480</b>", "<b>Configurable</b>").replace("<b>39 · 24 FPS</b>", "<b>User defined · 24 FPS</b>").replace("<b>Euler · 4 steps</b>", "<b>Euler · User defined</b>");

test_app.PAGE = test_app.PAGE.replace("</style>", ".field-hint{display:block;margin-top:5px;color:#8799af;font-size:10px;line-height:1.4}#imagePreviewWrap[hidden]{display:none!important}.section-head{margin:18px 0 6px;padding-top:12px;border-top:1px solid #304054;color:#cbd8e8;font-size:10px;font-weight:900;letter-spacing:1px}.row.three{grid-template-columns:repeat(3,minmax(0,1fr))}.image-drop{min-height:122px;border:1px dashed #526982;border-radius:12px;background:#0d151f;display:flex;align-items:center;justify-content:center;padding:12px;cursor:pointer;text-align:center;color:#cbd8e8}.upload-mark{margin:0 auto 7px;width:32px;height:32px;border-radius:10px;background:#20364f;color:#a9cbff;font-size:23px;line-height:30px}.image-drop small{display:block;color:#8799af;font-size:11px;margin-top:5px}#imagePreviewWrap{display:flex;align-items:center;gap:12px}#imagePreviewWrap img{width:auto;max-width:180px;height:112px;object-fit:contain;display:block;border-radius:9px;border:1px solid #344a63}.icon-button{width:36px;height:36px;padding:0;border-radius:50%;background:#42232d;color:#ffc0c9;font-size:24px;line-height:1;border:1px solid #77404e;cursor:pointer}@media(max-width:800px){.row.three{grid-template-columns:repeat(3,minmax(0,1fr))}}</style>");
test_app.PAGE = test_app.PAGE.replace("</script>", "\n".join([
"const prefIds=['prompt','width','height','frames','steps','seed','budget','cudaRowTile','turboPath','turboStrength','mysticPath','mysticStrength'];",
"const prefKey='h3.exp.vdn.preferences.v2',dbName='h3-exp-vdn-assets',storeName='images',imageKey='first-frame';",
"function savePrefs(){const p={};prefIds.forEach(id=>p[id]=$(id).value);try{localStorage.setItem(prefKey,JSON.stringify(p));}catch(e){}}",
"function restorePrefs(){try{const p=JSON.parse(localStorage.getItem(prefKey)||'{}');prefIds.forEach(id=>{if(p[id]!==undefined)$(id).value=p[id];});}catch(e){}}",
"function openDb(){return new Promise((ok,no)=>{const r=indexedDB.open(dbName,1);r.onupgradeneeded=()=>r.result.createObjectStore(storeName);r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error);});}",
"async function saveBlob(b){const d=await openDb();await new Promise((ok,no)=>{const t=d.transaction(storeName,'readwrite');t.objectStore(storeName).put(b,imageKey);t.oncomplete=ok;t.onerror=()=>no(t.error);});d.close();}",
"async function readBlob(){const d=await openDb();const b=await new Promise((ok,no)=>{const r=d.transaction(storeName).objectStore(storeName).get(imageKey);r.onsuccess=()=>ok(r.result||null);r.onerror=()=>no(r.error);});d.close();return b;}",
"async function deleteBlob(){const d=await openDb();await new Promise((ok,no)=>{const t=d.transaction(storeName,'readwrite');t.objectStore(storeName).delete(imageKey);t.oncomplete=ok;t.onerror=()=>no(t.error);});d.close();}",
"function showBlob(b){if(!b)return;window.__h3ChosenImage=b;const old=$('imagePreview').src;if(old.startsWith('blob:'))URL.revokeObjectURL(old);$('imagePreview').src=URL.createObjectURL(b);$('imageEmpty').hidden=true;$('imagePreviewWrap').hidden=false;}",
"restorePrefs();prefIds.forEach(id=>$(id).addEventListener('input',savePrefs));",
"function snapH3Frames(n){n=Math.max(5,Math.ceil(Number(n)||5));return 5+17*Math.ceil((n-5)/17);}",
"$('frames').addEventListener('change',()=>{const n=snapH3Frames($('frames').value);$('frames').value=n;savePrefs();});",
"$('imageDrop').addEventListener('click',e=>{if(!e.target.closest('#removeImage'))$('i2vImage').click();});",
"$('i2vImage').addEventListener('change',async()=>{const f=$('i2vImage').files[0];if(!f)return;if(!['image/png','image/jpeg','image/webp'].includes(f.type)||f.size>20*1024*1024){$('stage').textContent='Use PNG/JPG/WEBP up to 20 MB.';$('i2vImage').value='';return;}showBlob(f);try{await saveBlob(f);}catch(e){$('stage').textContent='Could not save image in browser storage: '+e.message;}});",
"$('removeImage').addEventListener('click',async()=>{window.__h3ChosenImage=null;$('i2vImage').value='';$('imagePreviewWrap').hidden=true;$('imageEmpty').hidden=false;$('imagePreview').removeAttribute('src');try{await deleteBlob();}catch(e){}});",
"(async()=>{try{const b=await readBlob();if(b)showBlob(b);}catch(e){}})();",
"</script>"
]));


# Prototype styling: retain the dark layout and use a vivid pink live progress bar.
test_app.PAGE = test_app.PAGE.replace(
    "background:linear-gradient(90deg,#548de7,#8bb6ff)",
    "background:linear-gradient(90deg,#ff4fa3,#ff8ac4);box-shadow:0 0 14px rgba(255,79,163,.38)",
)
test_app.PAGE = test_app.PAGE.replace(
    '<span>Elapsed <b id="elapsed">00:00:00</b></span>',
    '<span>Elapsed <b id="elapsed">00:00:00</b> &nbsp;·&nbsp; ETA <b id="eta">—</b></span>',
)
test_app.PAGE = test_app.PAGE.replace(
    "$('state').textContent=(s.state||'idle').toUpperCase();$('elapsed').textContent=clock(s.elapsed_seconds);",
    "$('state').textContent=(s.state||'idle').toUpperCase();$('elapsed').textContent=clock(s.elapsed_seconds);\n const doneNow=Number(s.completed)||0,totalNow=Number(s.total)||0,elapsedNow=Number(s.elapsed_seconds)||0;\n const remaining=(doneNow>0&&totalNow>doneNow)?elapsedNow*(totalNow-doneNow)/doneNow:null;\n $('eta').textContent=s.state==='completed'?'Complete':(s.state==='error'||s.state==='cancelled'?'—':(remaining!==null&&Number.isFinite(remaining)?clock(remaining):'Calculating…'));",
)

test_app.PORT = 7876
test_app.app.config["MAX_CONTENT_LENGTH"] = 21 * 1024 * 1024

# Inject the optional uploaded image into the existing pipeline call only for
# this worker thread. The original T2V worker, pipeline, and production files
# remain unchanged.
_original_generate_capture = test_app._generate_with_profile_capture

def _generate_with_optional_i2v(pipeline, **kwargs):
    image_path = getattr(_worker_context, "image_path", None)
    kwargs.update(width=getattr(_worker_context, "width", DEFAULT_WIDTH),
        height=getattr(_worker_context, "height", DEFAULT_HEIGHT),
        frames=getattr(_worker_context, "frames", DEFAULT_FRAMES),
        steps=getattr(_worker_context, "steps", EXPERIMENT_STEPS))
    if image_path:
        kwargs["image_path"] = image_path
    return _original_generate_capture(pipeline, **kwargs)

test_app._generate_with_profile_capture = _generate_with_optional_i2v

_original_experimental_worker = _run_test_with_experimental_report

def _run_test_with_optional_i2v(*args, image_path=None, run_config=None, **kwargs):
    c = run_config or {}
    _worker_context.image_path = image_path
    _worker_context.width = c.get("width", DEFAULT_WIDTH)
    _worker_context.height = c.get("height", DEFAULT_HEIGHT)
    _worker_context.frames = c.get("frames", DEFAULT_FRAMES)
    _worker_context.steps = c.get("steps", EXPERIMENT_STEPS)
    _worker_context.tokens_per_frame = _tokens_per_frame(_worker_context.width, _worker_context.height)
    test_app.STEPS = _worker_context.steps
    try:
        _original_experimental_worker(*args, **kwargs)
        with test_app._lock:
            report = test_app._state.get("result")
            if isinstance(report, dict):
                t = report.setdefault("test", {})
                t.update(mode="I2V" if image_path else "T2V",
                    width=_worker_context.width, height=_worker_context.height,
                    frames=_worker_context.frames, steps=_worker_context.steps)
                if image_path:
                    t["first_frame_conditioning"] = True
    finally:
        _worker_context.image_path = None
        _worker_context.width, _worker_context.height = DEFAULT_WIDTH, DEFAULT_HEIGHT
        _worker_context.frames, _worker_context.steps = DEFAULT_FRAMES, EXPERIMENT_STEPS
        _worker_context.tokens_per_frame = TOKENS_PER_FRAME
        test_app.STEPS = EXPERIMENT_STEPS
        if image_path:
            try:
                Path(image_path).unlink(missing_ok=True)
            except Exception:
                pass

test_app._run_test = _run_test_with_optional_i2v

def _experimental_api_run():
    with test_app._lock:
        if test_app._state["worker_active"] or test_app._state["state"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A generation is already running."}), 409
    if not test_app.Q4_MODEL_PATH.is_file():
        return jsonify({"error": f"Q4_K model not found: {test_app.Q4_MODEL_PATH}"}), 400

    data = request.form
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Enter a prompt."}), 400
    try:
        width, height = int(data.get("width", DEFAULT_WIDTH)), int(data.get("height", DEFAULT_HEIGHT))
        frames, steps = int(data.get("frames", DEFAULT_FRAMES)), int(data.get("steps", EXPERIMENT_STEPS))
        frames = 5 + 17 * __import__("math").ceil((max(5, frames) - 5) / 17)
        if not (256 <= width <= 1024 and 256 <= height <= 1024 and width % 32 == 0 and height % 32 == 0):
            raise ValueError("Width and height must be 256–1024 and multiples of 32.")
        if not 5 <= frames <= 257:
            raise ValueError("H3 frame count must resolve to a valid 5 + 17*n count (maximum 243 within this test app).")
        if steps < 1:
            raise ValueError("Steps must be at least 1.")
        _tokens_per_frame(width, height)
        seed_raw = data.get("seed", "42")
        seed = int(seed_raw)
        if float(seed_raw) != seed:
            raise ValueError()
        budget = float(data.get("budget", "0.30"))
        cuda_row_tile = int(data.get("cudaRowTile", str(test_app.DEFAULT_CUDA_ROW_TILE)))
        turbo_strength = float(data.get("turboStrength", "1"))
        mystic_strength = float(data.get("mysticStrength", "0.9"))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Seed, budget, row tile and LoRA strengths must be valid numbers."}), 400
    if seed < -1 or budget not in test_app.BUDGETS or cuda_row_tile not in test_app.CUDA_ROW_TILE_OPTIONS:
        return jsonify({"error": "Invalid seed, attention budget or CUDA row tile."}), 400
    if not all(map(lambda x: __import__("math").isfinite(x) and x >= 0, (turbo_strength, mystic_strength))):
        return jsonify({"error": "LoRA strengths must be finite and non-negative."}), 400

    turbo_path = str(data.get("turboPath", "")).strip()
    mystic_path = str(data.get("mysticPath", "")).strip()
    if turbo_path and not Path(turbo_path).expanduser().is_file():
        return jsonify({"error": f"FL2VA Turbo LoRA not found: {turbo_path}"}), 400
    if mystic_path and not Path(mystic_path).expanduser().is_file():
        return jsonify({"error": f"Mystic-V5 LoRA not found: {mystic_path}"}), 400

    upload_path = None
    uploaded = request.files.get("image")
    if uploaded and uploaded.filename:
        suffix = Path(uploaded.filename).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            return jsonify({"error": "I2V image must be PNG, JPG or WEBP."}), 400
        payload = uploaded.read()
        if not payload or len(payload) > 20 * 1024 * 1024:
            return jsonify({"error": "I2V image must be non-empty and no larger than 20 MB."}), 400
        try:
            from io import BytesIO
            with Image.open(BytesIO(payload)) as probe:
                probe.verify()
        except Exception:
            return jsonify({"error": "Uploaded I2V image is not a valid image file."}), 400
        upload_dir = Path(test_app.SETTINGS.output_dir) / "experimental_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        upload_path = upload_dir / f"exp_i2v_{uuid.uuid4().hex}{suffix}"
        upload_path.write_bytes(payload)

    run_config = {"width": width, "height": height, "frames": frames, "steps": steps}
    with test_app._lock:
        test_app._state.update(state="queued", worker_active=True, stage="Queued",
            completed=0, total=steps * 50, started=None,
            elapsed_seconds=0.0, result=None, error=None)
    try:
        threading.Thread(
            target=test_app._run_test,
            args=(prompt, seed, budget, cuda_row_tile, turbo_path, turbo_strength, mystic_path, mystic_strength),
            kwargs={"image_path": str(upload_path) if upload_path else None, "run_config": run_config},
            daemon=True, name="h3-proto-beta-test",
        ).start()
    except Exception:
        if upload_path:
            upload_path.unlink(missing_ok=True)
        with test_app._lock:
            test_app._state.update(worker_active=False, state="error", error="Could not start generation worker.")
        raise
    return jsonify({"state": "queued", "mode": "I2V" if upload_path else "T2V"}), 202

test_app.app.view_functions["api_run"] = _experimental_api_run

if __name__ == "__main__":
    print(
        "[PROTO BETA] MiniMax H3 Studio: http://127.0.0.1:7876 | "
        f"window_radius={WINDOW_RADIUS} | default_steps={EXPERIMENT_STEPS} | canvas={DEFAULT_WIDTH}x{DEFAULT_HEIGHT}x{DEFAULT_FRAMES}",
        flush=True,
    )
    test_app.app.run(host="127.0.0.1", port=test_app.PORT, debug=False, threaded=True)
