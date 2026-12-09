"""REF2VA reference-image VAE stage test (no transformer sampling).

Run: python debug_test_ref2va_images_app.py
Open: http://127.0.0.1:7868
"""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template_string, request
from PIL import Image, UnidentifiedImageError

from management.settings import SETTINGS
from engine.ref2va_images import Ref2VAImageEncoder, prepare_reference_image
from engine.ref2va_qwen import inspect_ref2va_qwen_support, run_ref2va_qwen_runtime_preflight, run_ref2va_qwen_image_test

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024
_lock = threading.Lock()
_state = {"status": "idle", "stage": "Ready", "result": None, "error": None}
_qwen_state = {"status": "idle", "stage": "Ready", "result": None, "error": None}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · REF2VA Image References</title>
<style>
:root{color-scheme:dark;--bg:#090c12;--panel:#121925;--line:#293548;--text:#edf2fa;--muted:#8996aa;--pink:#ee69b5;--green:#70d9a8}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% 0,#302039 0,transparent 34%),var(--bg);color:var(--text);font:14px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:880px;margin:42px auto;padding:0 20px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:22px;margin-bottom:16px}
header{display:flex;align-items:center;gap:13px;margin-bottom:22px}.logo{width:44px;height:44px;border-radius:12px;background:#292039;border:1px solid #69456b;color:#ff9bd0;display:grid;place-items:center;font-weight:900;font-size:18px}
h1{font-size:21px;margin:0}h2{font-size:13px;margin:0 0 12px;letter-spacing:.8px}.muted{color:var(--muted);font-size:12px}
.notice{padding:11px 13px;border:1px solid #5a4930;background:#211b12;color:#e6c995;border-radius:10px;margin:14px 0;font-size:12px}
input{width:100%;background:#090e16;border:1px solid #344258;color:var(--text);border-radius:9px;padding:12px}
button{margin-top:14px;background:linear-gradient(100deg,#dc559f,#f18ac4);color:#240d1c;border:0;border-radius:9px;padding:12px 18px;font-weight:900;cursor:pointer}
button:disabled{opacity:.45;cursor:wait}.stage{color:var(--pink);font-size:12px;margin-left:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#080d14;border:1px solid #273346;border-radius:10px;padding:15px;font:12px/1.55 Consolas,monospace;color:#dce5f2;min-height:90px}
footer{color:#697589;text-align:center;font-size:10px;margin:20px}
</style></head><body><main>
<header><div class="logo">H3</div><div><h1>REF2VA · Image reference test</h1><div class="muted">Stage 2 · Independent reference-image VAE encoding</div></div></header>
<section class="panel">
<h2>REFERENCE IMAGES</h2>
<div class="muted">Add up to 9 images in the order the model should read them. Images are processed sequentially in memory; no image or latent files are written.</div>
<div class="notice"><b>Scope:</b> this validates the official REF2VA image resize and VAE latent path only. It does not run Qwen3-VL conditioning or transformer sampling yet. It is separate from FL2VA first-frame I2V.</div>
<input id="images" type="file" accept="image/*" multiple>
<button id="run">ENCODE REFERENCES</button><span class="stage" id="stage">Ready</span>
</section>
<section class="panel"><h2>QWEN3-VL IMAGE CONDITIONING TEST</h2><div class="muted">Enter the normal REF2VA video-generation prompt. Reference images are presented separately as ordered &lt;Picture 1&gt;, &lt;Picture 2&gt;… chunks. Qwen runs on CPU; no transformer sampling.</div><label for="prompt" class="muted">GENERATION PROMPT</label><input id="prompt" type="text" placeholder="Describe the video you want to generate…" style="margin-top:6px"><button id="qwen-run">TEST QWEN IMAGE + HIDDEN STATES</button><span class="stage" id="qwen-stage">Ready</span><pre id="qwen-result">Select reference images and enter a prompt.</pre>
</section>
<section class="panel"><h2>IMAGE ENCODING RESULT</h2><pre id="result">Select one or more reference images.</pre></section>
<footer>REF2VA-only diagnostic · port 7868 · no FL2VA or production app changes · no intermediate files</footer>
</main>
<script>
const input=document.getElementById('images'),run=document.getElementById('run'),stage=document.getElementById('stage'),out=document.getElementById('result');
const qrun=document.getElementById('qwen-run'),qstage=document.getElementById('qwen-stage'),qout=document.getElementById('qwen-result');
async function refreshQwen(){try{const r=await fetch('/api/qwen-state',{cache:'no-store'}),s=await r.json();qstage.textContent=s.stage||s.status;if(s.status==='running'){setTimeout(refreshQwen,500);return;}qrun.disabled=false;if(s.result)qout.textContent=JSON.stringify(s.result,null,2);else if(s.error)qout.textContent=JSON.stringify({status:'FAILED',error:s.error},null,2);}catch(e){qstage.textContent='Status unavailable';}}
qrun.onclick=async()=>{const files=[...input.files];const prompt=document.getElementById('prompt').value.trim();if(!files.length){qout.textContent='Choose at least one reference image first.';return;}if(!prompt){qout.textContent='Enter a prompt first.';return;}if(files.length>9){qout.textContent='REF2VA supports up to 9 image references.';return;}const form=new FormData();form.append('prompt',prompt);for(const f of files)form.append('images',f);qrun.disabled=true;qout.textContent='Preparing shared images, then evaluating Qwen on CPU…';qstage.textContent='Starting';try{const r=await fetch('/api/qwen-image-test',{method:'POST',body:form});const d=await r.json();if(!r.ok)throw Error(d.error||'Could not start Qwen image test');refreshQwen();}catch(e){qrun.disabled=false;qout.textContent=e.message;qstage.textContent='Failed';}};
async function refresh(){try{const r=await fetch('/api/state',{cache:'no-store'}),s=await r.json();stage.textContent=s.stage||s.status;if(s.status==='running'){setTimeout(refresh,500);return;}run.disabled=false;if(s.result)out.textContent=JSON.stringify(s.result,null,2);else if(s.error)out.textContent=JSON.stringify({status:'FAILED',error:s.error},null,2);}catch(e){stage.textContent='Status unavailable';}}
run.onclick=async()=>{const files=[...input.files];if(!files.length){out.textContent='Choose at least one image.';return;}if(files.length>9){out.textContent='REF2VA supports up to 9 image references.';return;}const form=new FormData();for(const f of files)form.append('images',f);run.disabled=true;out.textContent='Preparing image references…';stage.textContent='Starting';try{const r=await fetch('/api/encode',{method:'POST',body:form});const d=await r.json();if(!r.ok)throw Error(d.error||'Could not start image encoding');refresh();}catch(e){run.disabled=false;out.textContent=e.message;stage.textContent='Failed';}};
</script></body></html>"""


def _set_stage(value: str) -> None:
    with _lock:
        _state["stage"] = value


def _worker(images: list[tuple[str, bytes]]) -> None:
    encoder = None
    started = time.perf_counter()
    results = []
    try:
        _set_stage("Loading tiled H3 video-VAE encoder")
        encoder = Ref2VAImageEncoder(SETTINGS.video_vae_path)
        for index, (filename, payload) in enumerate(images, start=1):
            _set_stage(f"Encoding reference {index}/{len(images)} · {filename}")
            try:
                with Image.open(io.BytesIO(payload)) as source:
                    source.load()
                    image = source.convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"Could not decode image {filename!r}: {exc}") from exc
            image_started = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            latent, info = encoder.encode(image)
            torch.cuda.synchronize()
            info.update({
                "index": index,
                "filename": Path(filename).name,
                "elapsed_seconds": round(time.perf_counter() - image_started, 2),
                "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            })
            results.append(info)
            del latent, image
        result = {
            "status": "PASS",
            "stage": "REF2VA image VAE encoding",
            "reference_count": len(results),
            "total_elapsed_seconds": round(time.perf_counter() - started, 2),
            "encoder": "H3 tiled video-VAE · posterior sample seed 42",
            "resize_policy": "Scalerack Magic Kernel Sharp v2021 · aspect-preserving · no crop · no upscale · short edge capped at 2048 · nearest 32",
            "transformer_sampling": False,
            "qwen3vl_vision_preflight": inspect_ref2va_qwen_support(),
            "references": results,
        }
        with _lock:
            _state.update(status="complete", stage="Image reference test passed", result=result, error=None)
    except Exception as exc:
        with _lock:
            _state.update(status="error", stage="Image reference test failed", result=None,
                          error=f"{type(exc).__name__}: {exc}")
    finally:
        if encoder is not None:
            encoder.close()



def _qwen_worker() -> None:
    try:
        with _lock:
            _qwen_state.update(status="running", stage="Loading Qwen + mmproj on CPU", result=None, error=None)
        result = run_ref2va_qwen_runtime_preflight()
        with _lock:
            _qwen_state.update(status="complete", stage="Qwen vision load passed", result=result, error=None)
    except Exception as exc:
        with _lock:
            _qwen_state.update(status="error", stage="Qwen vision load failed", result=None,
                               error=f"{type(exc).__name__}: {exc}")


def _qwen_image_worker(prompt: str, images: list[tuple[str, bytes]]) -> None:
    encoder = None
    try:
        with _lock:
            _qwen_state.update(status="running", stage="Preparing shared Scalerack images", result=None, error=None)
        prepared_images = []
        image_info = []
        for index, (filename, payload) in enumerate(images, start=1):
            with Image.open(io.BytesIO(payload)) as source:
                source.load()
                prepared, info = prepare_reference_image(source)
            prepared_images.append(prepared)
            image_info.append({"index": index, "filename": Path(filename).name, **info})

        # VAE consumes the prepared objects first; Qwen then receives those exact
        # same in-memory RGB objects, not independently resized source images.
        with _lock:
            _qwen_state["stage"] = "Encoding shared images with H3 VAE"
        encoder = Ref2VAImageEncoder(SETTINGS.video_vae_path)
        vae_results = []
        for index, (prepared, info) in enumerate(zip(prepared_images, image_info), start=1):
            latent, latent_info = encoder.encode_prepared(prepared)
            vae_results.append({
                "index": index,
                "latent_shape": list(latent.shape),
                "packed_video_rows": latent_info["packed_video_rows"],
                "width": info["width"],
                "height": info["height"],
            })
            del latent
        encoder.close()
        encoder = None

        with _lock:
            _qwen_state["stage"] = "Evaluating Qwen vision + capturing prompt states on CPU"
        qwen_result = run_ref2va_qwen_image_test(prompt, prepared_images)
        result = {
            **qwen_result,
            "shared_preprocessing": "PASS · one Scalerack Magic Kernel Sharp v2021 prepared RGB image per reference, reused by H3 VAE and Qwen MTMD",
            "vae_reference_results": vae_results,
            "transformer_sampling": False,
        }
        with _lock:
            _qwen_state.update(status="complete", stage="Qwen image + hidden-state test passed", result=result, error=None)
    except Exception as exc:
        with _lock:
            _qwen_state.update(status="error", stage="Qwen image test failed", result=None,
                               error=f"{type(exc).__name__}: {exc}")
    finally:
        if encoder is not None:
            encoder.close()


@app.post("/api/qwen-image-test")
def qwen_image_test():
    files = request.files.getlist("images")
    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "A text prompt is required."}), 400
    if not files or len(files) > 9:
        return jsonify({"error": "Provide between 1 and 9 reference images."}), 400
    images = []
    total_bytes = 0
    for item in files:
        payload = item.read()
        total_bytes += len(payload)
        if not payload:
            return jsonify({"error": f"Empty image upload: {item.filename}"}), 400
        images.append((item.filename or "reference", payload))
    if total_bytes > 140 * 1024 * 1024:
        return jsonify({"error": "Combined image uploads exceed 140 MiB."}), 413
    with _lock:
        if _qwen_state["status"] == "running" or _state["status"] == "running":
            return jsonify({"error": "Another REF2VA image/VAE test is already running."}), 409
        _qwen_state.update(status="running", stage="Starting shared-image test", result=None, error=None)
    threading.Thread(target=_qwen_image_worker, args=(prompt, images), daemon=True,
                     name="h3-ref2va-qwen-image-test").start()
    return jsonify({"status": "running"}), 202


@app.get("/api/qwen-state")
def qwen_state():
    with _lock:
        return jsonify(dict(_qwen_state))


@app.post("/api/qwen-preflight")
def qwen_preflight():
    with _lock:
        if _qwen_state["status"] == "running":
            return jsonify({"error": "Qwen preflight is already running."}), 409
        _qwen_state.update(status="running", stage="Starting Qwen preflight", result=None, error=None)
    threading.Thread(target=_qwen_worker, daemon=True, name="h3-ref2va-qwen-preflight").start()
    return jsonify({"status": "running"}), 202


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/state")
def state():
    with _lock:
        return jsonify(dict(_state))


@app.post("/api/encode")
def encode():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "At least one image is required."}), 400
    if len(files) > 9:
        return jsonify({"error": "REF2VA accepts at most 9 image references."}), 400
    payloads = []
    total_bytes = 0
    for item in files:
        payload = item.read()
        total_bytes += len(payload)
        if not payload:
            return jsonify({"error": f"Empty image upload: {item.filename}"}), 400
        payloads.append((item.filename or "reference", payload))
    if total_bytes > 140 * 1024 * 1024:
        return jsonify({"error": "Combined image uploads exceed 140 MiB."}), 413
    with _lock:
        if _state["status"] == "running" or _qwen_state["status"] == "running":
            return jsonify({"error": "Another REF2VA image/VAE test is already running."}), 409
        _state.update(status="running", stage="Starting image-reference encoding", result=None, error=None)
    threading.Thread(target=_worker, args=(payloads,), daemon=True,
                     name="h3-ref2va-image-reference-test").start()
    return jsonify({"status": "running"}), 202


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7868, debug=False, threaded=True)
