"""Standalone dark REF2VA image-reference generation studio.

Run: python ref2va_app.py
Open: http://127.0.0.1:7869
"""
from __future__ import annotations

import io
import logging
import math
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file
from PIL import Image, UnidentifiedImageError

from engine.ref2va_pipeline import Ref2VAPipeline

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024
_lock = threading.RLock()
_state = {
    "status": "idle", "stage": "Ready", "completed": 0, "total": 0,
    "elapsed_seconds": 0.0, "result": None, "error": None,
    "video_path": None, "audio_path": None, "started": None,
}
_pipeline: Ref2VAPipeline | None = None

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · REF2VA Studio</title>
<style>
:root{color-scheme:dark;--bg:#080b11;--panel:#111824;--panel2:#0b111a;--line:#283448;--text:#eaf0f8;--muted:#8c9bb0;--accent:#e76eb4;--green:#69d5a2;--red:#e87979}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 82% -5%,#39203b 0,transparent 35%),var(--bg);color:var(--text);font:14px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:1100px;margin:34px auto;padding:0 20px}.top{display:flex;align-items:center;gap:14px;margin-bottom:22px}.logo{width:46px;height:46px;border-radius:13px;background:#2b1c31;border:1px solid #684465;color:#ff9bd0;display:grid;place-items:center;font-size:18px;font-weight:900}
h1{font-size:22px;margin:0}.sub{color:var(--muted);font-size:12px}.layout{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(320px,.95fr);gap:16px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:15px;padding:20px;margin-bottom:16px}
h2{font-size:12px;letter-spacing:1px;margin:0 0 13px;color:#f3c4df}.muted{color:var(--muted);font-size:12px}
label{display:block;color:#b9c5d5;font-size:11px;letter-spacing:.5px;margin:12px 0 5px}
input,textarea{width:100%;background:var(--panel2);border:1px solid #344258;color:var(--text);border-radius:9px;padding:11px;font:inherit}
textarea{min-height:84px;resize:vertical}.fields{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.lora-section{margin-top:20px;padding-top:17px;border-top:1px solid var(--line)}.lora-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px}.lora-heading h2{margin:0}.lora-grid{display:grid;grid-template-columns:1fr;gap:11px}.lora-card{min-width:0;padding:14px;background:var(--panel2);border:1px solid #2c394d;border-radius:11px}.lora-card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px}.lora-card-title{font-size:12px;font-weight:800;letter-spacing:.7px;color:#f3c4df}.lora-card-tag{font-size:10px;color:var(--green);border:1px solid #315846;border-radius:20px;padding:2px 8px}.lora-card label{margin:8px 0 5px}.lora-card input[type=text]{font-size:12px;letter-spacing:0}.lora-strength{max-width:170px}.lora-strength input{padding:9px 10px}
button{border:0;border-radius:9px;padding:11px 16px;font-weight:800;cursor:pointer;background:linear-gradient(100deg,#d94f9a,#f18ac4);color:#260d1d}
button:disabled{opacity:.45;cursor:wait}.secondary{background:#202b3b;color:#dbe5f2;border:1px solid #3a4960}.danger{background:#49242a;color:#ffd7d7;border:1px solid #754047}
.actions{display:flex;gap:9px;align-items:center;margin-top:15px;flex-wrap:wrap}
#previews{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin-top:12px}.thumb{position:relative;background:#080d14;border:1px solid #344258;border-radius:10px;overflow:hidden;min-width:0}.thumb img{width:100%;height:160px;object-fit:contain;display:block;background:#05080d}.thumb span{display:block;padding:6px 8px;font-size:10px;color:#c4cfdd;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.thumb button{position:absolute;right:5px;top:5px;padding:4px 8px;background:#101722dd;color:white;border:1px solid #69778b}
.status{display:flex;justify-content:space-between;gap:12px;color:var(--muted);font-size:12px}.bar{height:7px;background:#202b3b;border-radius:20px;overflow:hidden;margin:10px 0 12px}.bar>i{display:block;height:100%;width:0;background:linear-gradient(90deg,#bd4b91,#f18ac4);transition:width .2s}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#080d14;border:1px solid #273346;border-radius:10px;padding:12px;font:11px/1.5 Consolas,monospace;color:#dce5f2;max-height:230px;overflow:auto}
video,audio{width:100%;margin-top:10px}#result{display:none}.pill{display:inline-block;padding:3px 8px;border:1px solid #42536b;border-radius:30px;color:#bdcadd;font-size:10px;margin:0 5px 5px 0}
.notice{border:1px solid #59432f;background:#211a13;color:#e4c79e;padding:10px 12px;border-radius:9px;font-size:11px;margin-top:12px}
@media(max-width:800px){.layout{grid-template-columns:1fr}.fields{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body><main>
<header class="top"><div class="logo">H3</div><div><h1>REF2VA Studio</h1><div class="sub">Reference images · multimodal Qwen3-VL · joint audio/video generation</div></div></header>
<div class="layout">
<div>
<section class="panel">
<h2>REFERENCE IMAGES <span class="pill">1–9 images</span></h2>
<div class="muted">Images retain their own aspect ratios. Scalerack Magic Kernel Sharp v2021 prepares each image once; the same RGB pixels feed Qwen vision and the H3 video VAE.</div>
<label for="images">ADD REFERENCE IMAGES</label><input id="images" type="file" accept="image/*" multiple>
<div id="previews"></div>
<div class="notice">This is the separate REF2VA image-reference path, not FL2VA first-frame I2V. Reference videos and reference audio are not enabled yet.</div>
<label for="prompt">VIDEO GENERATION PROMPT</label><textarea id="prompt" placeholder="Describe the video you want to generate…"></textarea>
<div class="fields">
<div><label for="width">WIDTH</label><input id="width" type="number" value="256" min="32" step="32"></div>
<div><label for="height">HEIGHT</label><input id="height" type="number" value="480" min="32" step="32"></div>
<div><label for="frames">FRAMES</label><input id="frames" type="number" value="5" min="5" step="17"></div>
<div><label for="fps">FPS</label><input id="fps" type="number" value="24" min="1" step="1"></div>
<div><label for="steps">STEPS</label><input id="steps" type="number" value="4" min="1" step="1"></div>
<div><label for="seed">SEED</label><input id="seed" type="number" value="42" min="0" step="1"></div>
</div>
<div class="lora-section">
<div class="lora-heading"><h2>LoRA ADAPTERS</h2><span class="muted">Independent paths and strengths · clear a path to disable</span></div>
<div class="lora-grid">
<div class="lora-card">
<div class="lora-card-head"><span class="lora-card-title">REF2V TURBO</span><span class="lora-card-tag">ADAPTER 01</span></div>
<label for="turbo_lora_path">TURBO LORA FILE</label>
<input id="turbo_lora_path" type="text" value="C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors">
<div class="lora-strength"><label for="turbo_lora_strength">TURBO STRENGTH</label><input id="turbo_lora_strength" type="number" value="1.0" min="0" max="4" step="0.05"></div>
</div>
<div class="lora-card">
<div class="lora-card-head"><span class="lora-card-title">MYSTIC V5 · REF2VA</span><span class="lora-card-tag">ADAPTER 02</span></div>
<label for="mystic_lora_path">MYSTIC LORA FILE</label>
<input id="mystic_lora_path" type="text" value="C:\Users\User\PycharmProjects\pythonProject\models\loras\Mystic-V5-ref2va.safetensors">
<div class="lora-strength"><label for="mystic_lora_strength">MYSTIC STRENGTH</label><input id="mystic_lora_strength" type="number" value="1.0" min="0" max="4" step="0.05"></div>
</div>
</div>
</div>
<div class="actions"><button id="run">GENERATE WITH REF2VA</button><button id="cancel" class="danger" disabled>CANCEL</button><span class="muted" id="image-count">0 / 9 images</span></div>
</section>
</div>
<div>
<section class="panel">
<h2>LIVE ACTIVITY</h2>
<div class="status"><span id="stage">Ready</span><span id="elapsed">00:00:00</span></div>
<div class="bar"><i id="progress"></i></div>
<div class="status"><span id="blocks">0 / 0 transformer blocks</span><span id="percent">0%</span></div>
<div class="muted" style="margin-top:12px">Fixed attention backend: Kitchen INT8 sparse 64Q × 32KV. Video attention budget: 30%, with the established early-step ramp.</div>
<pre id="report">Select reference images and enter a generation prompt.</pre>
</section>
<section class="panel">
<h2>RESULT</h2>
<div id="media" class="muted">Generated video and audio will appear here.</div>
<pre id="result"></pre>
</section>
</div>
</div>
<div class="sub" style="text-align:center;margin:12px">REF2VA only · port 7869 · no FL2VA production changes · no intermediate latent files</div>
</main>
<script>
const $=id=>document.getElementById(id);
let selected=[],polling=false,lastStarted=0;
function persist(){for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])localStorage.setItem('ref2va.'+id,$(id).value)}
function restore(){for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength']){const v=localStorage.getItem('ref2va.'+id);if(v!==null)$(id).value=v}}
restore();
for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])$(id).addEventListener('change',persist);
function renderImages(){
 $('previews').innerHTML='';selected.forEach((file,index)=>{
  const card=document.createElement('div');card.className='thumb';
  const img=document.createElement('img');img.src=URL.createObjectURL(file);
  const name=document.createElement('span');name.textContent=(index+1)+'. '+file.name;
  const remove=document.createElement('button');remove.textContent='×';remove.title='Remove image';
  remove.onclick=()=>{selected.splice(index,1);renderImages()};
  card.append(img,name,remove);$('previews').append(card);
 });
 $('image-count').textContent=selected.length+' / 9 images';
}
$('images').addEventListener('change',e=>{
 const incoming=Array.from(e.target.files||[]);
 for(const f of incoming){if(selected.length>=9)break;if(f.type.startsWith('image/'))selected.push(f)}
 e.target.value='';renderImages();
});
function setRunning(v){$('run').disabled=v;$('cancel').disabled=!v}
function hhmmss(seconds){seconds=Math.max(0,Math.floor(seconds||0));const h=String(Math.floor(seconds/3600)).padStart(2,'0'),m=String(Math.floor(seconds%3600/60)).padStart(2,'0'),s=String(seconds%60).padStart(2,'0');return h+':'+m+':'+s}
async function refresh(){
 try{
  const r=await fetch('/api/state',{cache:'no-store'}),s=await r.json();
  $('stage').textContent=s.stage||s.status;
  $('elapsed').textContent=hhmmss(s.elapsed_seconds);
  const total=s.total||0,done=s.completed||0,p=total?Math.min(100,done/total*100):0;
  $('progress').style.width=p+'%';$('blocks').textContent=done+' / '+total+' transformer blocks';$('percent').textContent=Math.round(p)+'%';
  if(s.status==='running'||s.status==='cancelling'){setRunning(true);setTimeout(refresh,650);return}
  setRunning(false);
  if(s.result){$('report').textContent=JSON.stringify(s.result,null,2);$('media').innerHTML='<video controls src="/api/video"></video><audio controls src="/api/audio"></audio>'}
  else if(s.error){$('report').textContent=JSON.stringify({status:'FAILED',error:s.error},null,2)}
  if(s.status==='completed')$('stage').textContent='Generation complete';
  if(s.status==='cancelled')$('stage').textContent='Generation cancelled';
 }catch(e){$('stage').textContent='Connection error'}
}
$('run').onclick=async()=>{
 if(!selected.length){alert('Select at least one reference image.');return}
 if(!$('prompt').value.trim()){alert('Enter a video-generation prompt.');return}
 persist();setRunning(true);$('report').textContent='Starting REF2VA…';$('media').textContent='Generation in progress.';
 const data=new FormData();data.append('prompt',$('prompt').value);
 for(const key of ['width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])data.append(key,$(key).value);
 selected.forEach(f=>data.append('images',f,f.name));
 try{const r=await fetch('/api/run',{method:'POST',body:data}),j=await r.json();if(!r.ok)throw new Error(j.error||'Could not start generation');refresh()}
 catch(e){setRunning(false);$('report').textContent=JSON.stringify({status:'FAILED',error:e.message},null,2)}
};
$('cancel').onclick=async()=>{await fetch('/api/cancel',{method:'POST'});$('stage').textContent='Cancelling at the next safe boundary…'};
</script></body></html>"""


def _run_generation(args: dict) -> None:
    global _pipeline
    started = time.perf_counter()
    pipeline = Ref2VAPipeline()
    with _lock:
        _pipeline = pipeline
        _state.update(
            status="running", stage="Starting REF2VA",
            completed=0, total=0, elapsed_seconds=0.0,
            result=None, error=None, video_path=None, audio_path=None,
            started=started,
        )

    def on_stage(value: str) -> None:
        with _lock:
            _state["stage"] = str(value)
            _state["elapsed_seconds"] = time.perf_counter() - started

    def on_progress(done: int, total: int) -> None:
        with _lock:
            _state["completed"] = int(done)
            _state["total"] = int(total)
            _state["elapsed_seconds"] = time.perf_counter() - started

    try:
        print(
            f"[REF2VA] Turbo LoRA: {args['turbo_lora_path'] or 'disabled'} "
            f"(strength={args['turbo_lora_strength']:g})",
            flush=True,
        )
        print(
            f"[REF2VA] Mystic REF2VA LoRA: {args['mystic_lora_path'] or 'disabled'} "
            f"(strength={args['mystic_lora_strength']:g})",
            flush=True,
        )
        pipeline.reset_cancel()
        result = pipeline.generate(
            prompt=args["prompt"],
            reference_images=args["images"],
            width=args["width"],
            height=args["height"],
            frames=args["frames"],
            fps=args["fps"],
            steps=args["steps"],
            seed=args["seed"],
            turbo_lora_path=args["turbo_lora_path"],
            turbo_lora_strength=args["turbo_lora_strength"],
            mystic_lora_path=args["mystic_lora_path"],
            mystic_lora_strength=args["mystic_lora_strength"],
            progress_callback=on_progress,
            stage_callback=on_stage,
        )
        elapsed = time.perf_counter() - started
        compact = {
            "status": "PASS",
            "task": "REF2VA · text + reference images → video + audio",
            "dimensions": f'{result["width"]}x{result["height"]}',
            "frames": result["frames"],
            "fps": result["fps"],
            "steps": result["steps"],
            "seed": result["seed"],
            "lora": result["lora"],
            "reference_count": result["reference_count"],
            "reference_latent_shapes": result["reference_latent_shapes"],
            "qwen_conditioning_shape": result["qwen"]["conditioning_shape"],
            "qwen_modality_rows": result["qwen"]["modality_rows"],
            "attention_backend": result["attention_backend"],
            "video_attention_budget": result["video_attention_budget"],
            "sampler_seconds": result["elapsed_seconds"],
            "wall_seconds": round(elapsed, 2),
            "video_latent_shape": result["video_latent_shape"],
            "audio_latent_shape": result["audio_latent_shape"],
            "memory": result["memory"],
        }
        with _lock:
            _state.update(
                status="completed", stage="Generation complete",
                completed=max(_state["completed"], _state["total"]),
                elapsed_seconds=elapsed, result=compact,
                video_path=result["video_path"], audio_path=result["audio_path"],
            )
    except Exception as exc:
        cancelled = type(exc).__name__ == "GenerationCancelled"
        with _lock:
            _state.update(
                status="cancelled" if cancelled else "error",
                stage="Generation cancelled" if cancelled else "Generation failed",
                error=None if cancelled else f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.perf_counter() - started,
            )
    finally:
        try:
            pipeline.close()
        except Exception:
            pass
        with _lock:
            _pipeline = None


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/state")
def state():
    with _lock:
        result = dict(_state)
        if result["started"] is not None and result["status"] in {"running", "cancelling"}:
            result["elapsed_seconds"] = time.perf_counter() - result["started"]
        result.pop("started", None)
    return jsonify(result)


@app.post("/api/run")
def run():
    with _lock:
        if _state["status"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A REF2VA generation is already running."}), 409
    try:
        prompt = str(request.form.get("prompt", "")).strip()
        width = int(request.form.get("width", 256))
        height = int(request.form.get("height", 256))
        frames = int(request.form.get("frames", 5))
        fps = float(request.form.get("fps", 24))
        steps = int(request.form.get("steps", 4))
        seed = int(request.form.get("seed", 42))
        turbo_lora_path = str(request.form.get("turbo_lora_path", "")).strip() or None
        turbo_lora_strength = float(request.form.get("turbo_lora_strength", 1.0))
        mystic_lora_path = str(request.form.get("mystic_lora_path", "")).strip() or None
        mystic_lora_strength = float(request.form.get("mystic_lora_strength", 1.0))
        for label, strength in (
            ("Turbo", turbo_lora_strength),
            ("Mystic", mystic_lora_strength),
        ):
            if not math.isfinite(strength) or not 0 <= strength <= 4:
                raise ValueError(f"{label} LoRA strength must be between 0 and 4.")
        uploads = request.files.getlist("images")
        if not prompt:
            raise ValueError("Enter a video-generation prompt.")
        if not 1 <= len(uploads) <= 9:
            raise ValueError("Select between 1 and 9 reference images.")
        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError("Width and height must be multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Frames must be 5 + 17*n (5, 22, 39, ...).")
        if not math.isfinite(fps) or fps <= 0 or steps < 1 or seed < 0:
            raise ValueError("FPS and steps must be positive; seed must be non-negative.")
        images = []
        for upload in uploads:
            try:
                with Image.open(upload.stream) as source:
                    images.append(source.convert("RGB").copy())
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"Invalid reference image: {upload.filename}") from exc
        args = {
            "prompt": prompt, "width": width, "height": height,
            "frames": frames, "fps": fps, "steps": steps,
            "seed": seed, "images": images,
            "turbo_lora_path": turbo_lora_path,
            "turbo_lora_strength": turbo_lora_strength,
            "mystic_lora_path": mystic_lora_path,
            "mystic_lora_strength": mystic_lora_strength,
        }
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    thread = threading.Thread(target=_run_generation, args=(args,), daemon=True)
    thread.start()
    return jsonify({"status": "queued"})


@app.post("/api/cancel")
def cancel():
    global _pipeline
    with _lock:
        if _state["status"] != "running" or _pipeline is None:
            return jsonify({"status": _state["status"]}), 409
        _state["status"] = "cancelling"
        _state["stage"] = "Cancelling at the next safe boundary"
        pipeline = _pipeline
    pipeline.cancel()
    return jsonify({"status": "cancelling"})


@app.get("/api/video")
def video():
    path = _state.get("video_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated video is available."}), 404
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.get("/api/audio")
def audio():
    path = _state.get("audio_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated audio is available."}), 404
    return send_file(path, mimetype="audio/wav", conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7869, debug=False, threaded=True)
