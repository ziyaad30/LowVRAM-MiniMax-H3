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
:root{color-scheme:dark;--bg:#090b10;--panel:#11151e;--panel2:#151b26;--line:#252d3a;--text:#edf0f7;--muted:#858fa2;--pink:#f05cae;--green:#69d6a5;--field:#0b0f16}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 82% -10%,#30203a 0,transparent 35%),radial-gradient(ellipse at 0 0,#17252a 0,transparent 28%),var(--bg);color:var(--text);font:14px/1.5 Inter,"Segoe UI",Arial,sans-serif;min-height:100vh}
main{max-width:1500px;margin:0 auto;padding:0 30px 32px}.top{height:86px;display:flex;align-items:center;gap:14px;margin:0 0 22px;border-bottom:1px solid var(--line)}.logo{width:42px;height:42px;border-radius:13px;background:linear-gradient(145deg,#352039,#15342c);border:1px solid #51405a;color:#ff8dc9;display:grid;place-items:center;font-size:17px;font-weight:900}.brand{font-size:15px;font-weight:800;letter-spacing:.2px}.brand small{display:block;font-size:9px;letter-spacing:1.9px;color:var(--muted);font-weight:700;margin-top:1px}.top-tag{margin-left:auto;border:1px solid #3c3441;background:#211a27;color:#f28dc7;padding:6px 10px;border-radius:8px;font-size:9px;font-weight:850;letter-spacing:1px}
h1{font-size:15px;margin:0}.sub{color:var(--muted);font-size:11px}.layout{display:grid;grid-template-columns:minmax(440px,1.05fr) minmax(380px,.95fr);gap:20px;align-items:start}.panel{background:linear-gradient(155deg,#151b26,#10141c);border:1px solid var(--line);border-radius:17px;padding:21px;margin-bottom:18px;box-shadow:0 16px 44px #0003;min-width:0}
h2{font-size:12px;letter-spacing:1px;margin:0 0 13px;color:#f3c4df}.muted{color:var(--muted);font-size:11px}.panel-kicker{font-size:9px;letter-spacing:1.8px;color:#a5adbd;font-weight:850;margin-bottom:4px}.panel-title{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}.panel-title h2{font-size:15px;letter-spacing:0;margin:0;color:var(--text)}
label{display:block;color:#b7bfce;font-size:10px;font-weight:750;letter-spacing:.35px;margin:11px 0 6px}
input,textarea{width:100%;background:var(--field);border:1px solid #2a3443;color:var(--text);border-radius:9px;padding:10px 11px;font:13px Inter,"Segoe UI",Arial,sans-serif;outline:none}input:focus,textarea:focus{border-color:#d45a9e;box-shadow:0 0 0 2px #f05cae20}input[type=file]{font-size:11px;padding:8px}textarea{min-height:105px;resize:vertical;line-height:1.5}
.fields{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px 12px}.lora-section{margin-top:20px;padding-top:17px;border-top:1px solid var(--line)}.lora-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px}.lora-heading h2{margin:0}.lora-grid{display:grid;grid-template-columns:1fr;gap:11px}.lora-card{min-width:0;padding:14px;background:#0d121a;border:1px solid #2c394d;border-radius:11px}.lora-card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:8px}.lora-card-title{font-size:12px;font-weight:800;letter-spacing:.7px;color:#f3c4df}.lora-card-tag{font-size:9px;color:var(--green);border:1px solid #315846;border-radius:20px;padding:3px 8px}.lora-card label{margin:8px 0 5px}.lora-card input[type=text]{font-size:12px;letter-spacing:0}.lora-strength{max-width:170px}.lora-strength input{padding:9px 10px}
button{font-family:inherit;border:0;border-radius:10px;padding:12px 16px;font-weight:900;cursor:pointer;background:linear-gradient(105deg,#ee5eaa,#ff8cc7);color:#210d1b;box-shadow:0 6px 20px #ed5ca933}button:disabled{opacity:.4;cursor:not-allowed}.secondary{background:#202b3b;color:#dbe5f2;border:1px solid #3a4960;box-shadow:none}.danger{background:#281821;color:#ff9baa;border:1px solid #663341;box-shadow:none}
.actions{display:flex;gap:9px;align-items:center;margin-top:17px;flex-wrap:wrap}
#previews{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:11px;margin-top:14px}.thumb{position:relative;background:linear-gradient(145deg,#111a26,#080d14);border:1px solid #303d50;border-radius:12px;overflow:hidden;min-width:0;box-shadow:0 8px 22px #0003;transition:border-color .15s,transform .15s}.thumb:hover{border-color:#8d5279;transform:translateY(-2px)}.thumb-media{height:170px;display:flex;align-items:center;justify-content:center;padding:8px;background:radial-gradient(ellipse at center,#172130,#080d14 72%);border-bottom:1px solid #263244}.thumb img{display:block;width:100%;height:100%;object-fit:contain;object-position:center;border-radius:5px}.thumb-index{position:absolute;left:9px;top:9px;min-width:23px;height:23px;padding:0 6px;display:grid;place-items:center;border:1px solid #ffffff26;border-radius:7px;background:#080d14dd;color:#f4d5e8;font-size:10px;font-weight:850;backdrop-filter:blur(8px)}.thumb-remove{position:absolute;right:8px;top:8px;width:25px;height:25px;padding:0;display:grid;place-items:center;background:#101722dd;color:#fff;border:1px solid #69778b;border-radius:7px;font-size:16px;line-height:1;box-shadow:none;opacity:.82}.thumb-remove:hover{opacity:1;background:#562b40}.thumb-meta{padding:8px 10px 9px;min-width:0}.thumb-name{display:block;color:#dce4ef;font-size:10px;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.thumb-dimensions{display:block;color:#8492a7;font-size:9px;margin-top:3px;font-variant-numeric:tabular-nums}
.status{display:flex;justify-content:space-between;gap:12px;color:var(--muted);font-size:11px}.bar{height:9px;background:#080b11;border:1px solid #34303d;border-radius:20px;overflow:hidden;margin:11px 0 13px}.bar>i{display:block;height:100%;width:0;background:linear-gradient(90deg,#d94399,#f05cae 62%,#ff9acb);transition:width .25s;box-shadow:0 0 16px #f05cae55}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0a0e15;border:1px solid #252e3a;border-radius:10px;padding:12px;font:10px/1.6 Consolas,monospace;color:#dce5f2;max-height:230px;overflow:auto}
video,audio{width:100%;margin-top:10px}#result{display:none}.pill{display:inline-block;padding:4px 9px;border:1px solid #42536b;border-radius:30px;color:#bdcadd;font-size:9px;margin:0 5px 5px 0}
.notice{border:1px solid #284d3d;background:#10231d;color:#a4e5c6;padding:10px 12px;border-radius:9px;font-size:10px;margin-top:12px}.notice b{color:#76dfae}
@media(max-width:980px){main{padding:0 16px 24px}.layout{grid-template-columns:1fr}.top{height:76px}}
@media(max-width:560px){.panel{padding:16px}.fields{grid-template-columns:repeat(2,minmax(0,1fr))}#previews{grid-template-columns:repeat(2,minmax(0,1fr))}.thumb-media{height:150px}}
</style></head><body><main>
<header class="top"><div class="logo">H3</div><div><div class="brand">H3 STUDIO <small>LOW-VRAM VIDEO GENERATION</small></div><div class="sub">Reference images · multimodal Qwen3-VL · joint audio/video generation</div></div><span class="top-tag">REF2VA · IMAGE REFERENCE</span></header>
<div class="layout">
<div>
<section class="panel">
<div class="panel-title"><div><div class="panel-kicker">INPUT</div><h2>Reference images</h2></div><span class="pill">1–9 IMAGES</span></div>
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
<div class="panel-title"><div><div class="panel-kicker">LIVE ACTIVITY</div><h2>Generation progress</h2></div><span class="pill" id="job-pill">READY</span></div>
<div class="status"><span id="stage">Ready</span><span id="elapsed">00:00:00</span></div>
<div class="bar"><i id="progress"></i></div>
<div class="status"><span id="blocks">0 / 0 transformer blocks</span><span id="percent">0%</span></div>
<div class="muted" style="margin-top:12px">Fixed attention backend: Kitchen INT8 sparse 64Q × 32KV. Video attention budget: 30%, with the established early-step ramp.</div>
<pre id="report">Select reference images and enter a generation prompt.</pre>
</section>
<section class="panel">
<div class="panel-title"><div><div class="panel-kicker">OUTPUT</div><h2>Generated result</h2></div></div>
<div id="media" class="muted">Generated video and audio will appear here.</div>
<pre id="result"></pre>
</section>
</div>
</div>
<div class="sub" style="text-align:center;margin:12px">REF2VA only · port 7869 · no FL2VA production changes · no intermediate latent files</div>
</main>
<script>
const $=id=>document.getElementById(id);
let selected=[],polling=false,lastStarted=0,thumbUrls=[];
function persist(){for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])localStorage.setItem('ref2va.'+id,$(id).value)}
function restore(){for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength']){const v=localStorage.getItem('ref2va.'+id);if(v!==null)$(id).value=v}}
restore();
for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])$(id).addEventListener('change',persist);
function renderImages(){
 thumbUrls.forEach(url=>URL.revokeObjectURL(url));thumbUrls=[];
 $('previews').innerHTML='';
 selected.forEach((file,index)=>{
  const card=document.createElement('div');card.className='thumb';
  const media=document.createElement('div');media.className='thumb-media';
  const img=document.createElement('img');const url=URL.createObjectURL(file);thumbUrls.push(url);img.src=url;img.alt='Reference image '+(index+1);
  const badge=document.createElement('span');badge.className='thumb-index';badge.textContent=String(index+1);
  const remove=document.createElement('button');remove.className='thumb-remove';remove.type='button';remove.textContent='×';remove.title='Remove image '+(index+1);
  remove.onclick=()=>{selected.splice(index,1);renderImages()};
  const meta=document.createElement('div');meta.className='thumb-meta';
  const name=document.createElement('span');name.className='thumb-name';name.textContent=file.name;name.title=file.name;
  const dimensions=document.createElement('span');dimensions.className='thumb-dimensions';dimensions.textContent='Loading dimensions…';
  img.onload=()=>{dimensions.textContent=img.naturalWidth+' × '+img.naturalHeight+' · '+(file.size/1048576).toFixed(2)+' MB'};
  img.onerror=()=>{dimensions.textContent=(file.size/1048576).toFixed(2)+' MB'};
  media.append(img);card.append(media,badge,remove);meta.append(name,dimensions);card.append(meta);$('previews').append(card);
 });
 $('image-count').textContent=selected.length+' / 9 images';
 $('job-pill').textContent=selected.length?'IMAGES READY':'READY';
}
$('images').addEventListener('change',e=>{
 const incoming=Array.from(e.target.files||[]);
 for(const f of incoming){if(selected.length>=9)break;if(f.type.startsWith('image/'))selected.push(f)}
 e.target.value='';renderImages();
});
function setRunning(v){$('run').disabled=v;$('cancel').disabled=!v;$('job-pill').textContent=v?'RUNNING':'READY'}
function hhmmss(seconds){seconds=Math.max(0,Math.floor(seconds||0));const h=String(Math.floor(seconds/3600)).padStart(2,'0'),m=String(Math.floor(seconds%3600/60)).padStart(2,'0'),s=String(seconds%60).padStart(2,'0');return h+':'+m+':'+s}
async function refresh(){
 try{
  const r=await fetch('/api/state',{cache:'no-store'}),s=await r.json();
  $('stage').textContent=s.stage||s.status;$('job-pill').textContent=(s.status||'idle').toUpperCase();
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
