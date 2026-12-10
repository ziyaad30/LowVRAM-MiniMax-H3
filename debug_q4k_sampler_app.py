"""Configurable Q4_K FL2VA sampler test.

Run: python debug_q4k_sampler_app.py
Defaults: Q4_K, Euler, 480x480, 39 frames, 1 step, seed 42.
Uses the existing H3Pipeline; no alternate engine or test/report files.
"""
from __future__ import annotations

import base64
import binascii
import math
import secrets
import tempfile
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

from management.settings import SETTINGS
from engine.pipeline import H3Pipeline
from engine.h3_sparse_native.attention import smoke_test


Q4_MODEL_PATH = SETTINGS.model_path.with_name(
    SETTINGS.model_path.name.replace("Q3_K", "Q4_K")
)
TEST_FRAMES = 39
TEST_FPS = 24
TEST_STEPS = 1
TEST_SEED = 42
TEST_SAMPLER = "euler"

app = Flask(__name__)
_lock = threading.RLock()
_active_pipeline: H3Pipeline | None = None
_state = {
    "state": "idle",
    "worker_active": False,
    "stage": "Ready",
    "completed": 0,
    "total": 50,
    "started": None,
    "elapsed_seconds": 0.0,
    "result": None,
    "error": None,
}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · Q4_K FL2VA Studio</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0b1017;color:#e8edf5;font:14px Segoe UI,Arial,sans-serif}
main{width:100%;max-width:none;margin:0;padding:30px clamp(18px,3vw,48px) 42px;display:grid;grid-template-columns:minmax(360px,1.05fr) minmax(380px,.95fr);gap:0 22px;align-items:start}h1,.sub{grid-column:1/-1}h1{margin-top:0}.settings-panel{grid-column:1;grid-row:3}.right-column{grid-column:2;grid-row:3;display:flex;flex-direction:column;gap:17px;min-width:0}.right-column .panel{margin-top:0}
h1{font-size:23px;margin:0 0 5px}
.sub{color:#91a0b4;font-size:12px}
.panel{background:#151e2a;border:1px solid #304054;border-radius:13px;padding:19px;margin-top:17px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.metric{background:#0e151e;border:1px solid #29394c;border-radius:9px;padding:12px}
.metric span{display:block;color:#8c9db2;font-size:9px;letter-spacing:1px;font-weight:800}
.metric b{display:block;margin-top:5px;font-size:16px;font-variant-numeric:tabular-nums}
button{border:0;border-radius:8px;padding:12px 18px;background:#8bb6ff;color:#101a28;font-weight:850;cursor:pointer}
button:disabled{opacity:.4;cursor:not-allowed}
button.cancel{background:#42232d;color:#ffb3c0;border:1px solid #77404e}
.actions{display:flex;gap:10px;margin-top:17px}
.track{height:18px;background:#080d13;border:1px solid #344255;border-radius:99px;overflow:hidden;margin-top:12px}
.fill{height:100%;width:0;background:linear-gradient(90deg,#548de7,#8bb6ff);transition:width .2s}
.meta{display:flex;justify-content:space-between;gap:12px;color:#9cabc0;font-size:11px;margin-top:8px}
#stage{font-weight:750;color:#dce8f8;margin-top:14px}
#validationError{margin-top:12px;padding:11px 13px;border:1px solid #b94b4b;border-radius:9px;background:#351b20;color:#ffd9dc;font-weight:700;white-space:pre-wrap}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0b1119;border:1px solid #29394c;border-radius:9px;padding:13px;color:#c8d7e9;font:11px/1.55 Consolas,monospace;max-height:420px;overflow:auto}
textarea{width:100%;min-height:82px;resize:vertical;background:#0b1119;border:1px solid #344255;border-radius:8px;color:#e8edf5;padding:10px;font:13px/1.5 Segoe UI,Arial}
.controls{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:14px}.control label{display:block;color:#91a0b4;font-size:10px;font-weight:800;letter-spacing:1px;margin-bottom:6px}.control input,.control select{width:100%;background:#0b1119;border:1px solid #344255;border-radius:8px;color:#e8edf5;padding:11px;font:15px Segoe UI,Arial}.control.full{grid-column:1/-1}.image-endpoint-grid{grid-column:1/-1;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.image-endpoint{min-width:0;display:flex;flex-direction:column;gap:10px}.image-endpoint .image-thumb{max-width:none;height:190px}.result-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px}.image-thumb[hidden]{display:none}.image-thumb{position:relative;display:inline-flex;align-items:center;justify-content:center;width:100%;max-width:320px;height:190px;background:#080d13;border:1px solid #344255;border-radius:9px;overflow:hidden}.image-thumb img{display:block;max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain}.remove-image{position:absolute;top:8px;right:8px;width:30px;height:30px;padding:0;border-radius:50%;background:#202b39;color:#fff;border:1px solid #718096;font-size:21px;line-height:1;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 8px #0009}.remove-image:hover{background:#713746}.result-head button{padding:8px 12px;font-size:11px}
video{width:100%;max-height:440px;background:#000;border-radius:9px;margin-top:12px}
@media(max-width:820px){main{grid-template-columns:minmax(0,1fr);padding:22px 16px 32px;gap:0}h1,.sub,.settings-panel,.right-column{grid-column:1;grid-row:auto}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.actions{flex-direction:row}}@media(max-width:480px){.actions{flex-direction:column}.panel{padding:15px}.controls{gap:9px}.image-endpoint-grid{grid-template-columns:1fr}}
</style></head>
<body><main>
<h1>MiniMax H3 · Q4_K FL2VA</h1>
<div class="sub">T2V + FL2VA first/last-frame conditioning · streamed Q4_K weights · Kitchen INT8 sparse attention</div>
<section class="panel settings-panel">
 <div class="grid">
  <div class="metric"><span>MODEL</span><b>Q4_K</b></div>
  <div class="metric"><span>RESOLUTION</span><b id="resolution">480 × 480</b></div>
  <div class="metric"><span>FPS</span><b>24</b></div>
  <div class="metric"><span>SAMPLER</span><b>Euler</b></div>
  <div class="metric"><span>SEED</span><b id="seedDisplay">42</b></div>
  <div class="metric"><span>ATTENTION</span><b id="attentionDisplay">30% sparse</b></div>
 </div>
 <div class="controls" id="imageControls">
  <div class="image-endpoint-grid">
   <div class="image-endpoint">
    <div class="control"><label for="imageInput">FIRST FRAME IMAGE · OPTIONAL</label><input id="imageInput" type="file" accept="image/png,image/jpeg,image/webp"></div>
    <div class="image-thumb" id="imageThumb" hidden><img id="imagePreview" alt="Selected first frame preview"><button class="remove-image" id="removeImage" type="button" aria-label="Remove first frame image" title="Remove first frame image">×</button></div>
   </div>
   <div class="image-endpoint">
    <div class="control"><label for="lastImageInput">LAST FRAME IMAGE · OPTIONAL</label><input id="lastImageInput" type="file" accept="image/png,image/jpeg,image/webp"></div>
    <div class="image-thumb" id="lastImageThumb" hidden><img id="lastImagePreview" alt="Selected last frame preview"><button class="remove-image" id="removeLastImage" type="button" aria-label="Remove last frame image" title="Remove last frame image">×</button></div>
   </div>
  </div>
 </div>
 <p class="sub" style="margin:15px 0 7px">PROMPT</p>
 <textarea id="prompt">A cinematic close-up of a musician playing piano in a warmly lit room, natural performance and synchronized sound.</textarea>
 <div class="controls">
   <div class="control"><label for="width">WIDTH</label><input id="width" type="number" min="32" step="32" value="480"></div>
  <div class="control"><label for="height">HEIGHT</label><input id="height" type="number" min="32" step="32" value="480"></div>
  <div class="control"><label for="frames">FRAME COUNT</label><input id="frames" type="number" min="5" step="17" value="39"></div>
  <div class="control"><label for="steps">SAMPLING STEPS</label><input id="steps" type="number" min="1" step="1" value="1"></div>
  <div class="control"><label for="seed">SEED (-1 = RANDOM)</label><input id="seed" type="number" min="-1" step="1" value="42"></div>
  <div class="control"><label for="sparseBudget">FIXED SPARSE ATTENTION</label><select id="sparseBudget"><option value="0.15">15% sparse</option><option value="0.20">20% sparse</option><option value="0.25">25% sparse</option><option value="0.30" selected>30% sparse</option><option value="0.40">40% sparse</option><option value="0.50">50% sparse</option><option value="1.00">Dense (100%)</option></select></div>
 </div>
 <p class="sub" id="duration" style="margin:8px 0 0">39 frames · 1.63 seconds at 24 FPS</p>
 <div class="controls">
  <div class="control"><label for="videoShift">VIDEO SHIFT</label><input id="videoShift" type="number" min="0" step="0.1" value="12"></div>
  <div class="control"><label for="audioShift">AUDIO SHIFT</label><input id="audioShift" type="number" min="0" step="0.1" value="3"></div>
 </div>
 <div class="controls">
  <div class="control full"><label for="turboPath">FL2VA TURBO LoRA PATH · OPTIONAL</label><input id="turboPath" type="text" placeholder="Full path to the FL2VA Turbo .safetensors file"></div>
  <div class="control"><label for="turboStrength">TURBO STRENGTH</label><input id="turboStrength" type="number" min="0" step="0.05" value="1"></div>
 </div>
 <p class="sub" style="margin:8px 0 0">Leave the path empty to run without Turbo.</p>
 <div class="controls">
  <div class="control full"><label for="mysticPath">MYSTIC-V5 LoRA PATH · OPTIONAL</label><input id="mysticPath" type="text" placeholder="Full path to the Mystic-V5 .safetensors file"></div>
  <div class="control"><label for="mysticStrength">MYSTIC-V5 STRENGTH</label><input id="mysticStrength" type="number" min="0" step="0.05" value="0.9"></div>
 </div>
 <div class="actions">
  <button id="run">RUN Q4_K TEST</button>
  <button class="cancel" id="cancel" disabled>CANCEL</button>
 </div>
</section>
<div class="right-column">
<section class="panel progress-panel">
 <div class="meta"><b id="state">IDLE</b><span>Elapsed <b id="elapsed">00:00:00</b></span></div>
 <div class="track"><div class="fill" id="fill"></div></div>
 <div class="meta"><span id="blocks">0 / 50 transformer blocks</span><span id="percent">0%</span></div>
 <div id="stage">Ready to run.</div>
 <div id="validationError" role="alert" aria-live="assertive" hidden></div>
</section>
<section class="panel results-panel" id="videoPanel" hidden>
 <pre id="report" hidden></pre>
 <video id="video" controls playsinline></video>
</section>
</div>
</main>
<script>
const $=id=>document.getElementById(id);
let poll=null;
let rememberedImageData=null;
let rememberedLastImageData=null;
const storageKey="lowvram_minimax_h3_q4k_sampler_v1";
const fixedSparseDefaultKey="lowvram_minimax_h3_fixed_sparse_default_v1";
const inputIds=["width","height","frames","steps","seed","sparseBudget","videoShift","audioShift","turboPath","turboStrength","mysticPath","mysticStrength","prompt"];
function persistInputs(){const values={};for(const id of inputIds)values[id]=$(id).value;values.imageData=rememberedImageData;values.lastImageData=rememberedLastImageData;try{localStorage.setItem(storageKey,JSON.stringify(values));}catch(e){$("stage").textContent="Settings saved; selected image is too large for browser storage.";}}
function restoreInputs(){try{const v=JSON.parse(localStorage.getItem(storageKey)||"{}");for(const id of inputIds)if(v[id]!==undefined)$(id).value=v[id];if(localStorage.getItem(fixedSparseDefaultKey)!=="1"){$("sparseBudget").value="0.30";localStorage.setItem(fixedSparseDefaultKey,"1");}rememberedImageData=v.imageData||null;rememberedLastImageData=v.lastImageData||null;if(rememberedImageData){$("imagePreview").src=rememberedImageData;$("imageThumb").hidden=false;}if(rememberedLastImageData){$("lastImagePreview").src=rememberedLastImageData;$("lastImageThumb").hidden=false;}}catch(e){localStorage.removeItem(storageKey);}}
const clock=s=>{s=Math.max(0,Math.floor(Number(s)||0));return [Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(v=>String(v).padStart(2,'0')).join(':')};
function render(s){
 const active=!!s.worker_active||['queued','running','cancelling'].includes(s.state);
 $('state').textContent=(s.state||'idle').toUpperCase();
 $('elapsed').textContent=clock(s.elapsed_seconds);
 $('stage').textContent=s.stage||'';
 const done=Number(s.completed)||0,total=Number(s.total)||50;
 const pct=s.state==='completed'?100:Math.min(100,done/Math.max(1,total)*100);
 $('fill').style.width=pct+'%';$('percent').textContent=Math.round(pct)+'%';
 $('blocks').textContent=done+' / '+total+' transformer blocks';
 $('run').disabled=active;$('cancel').disabled=!active;
 if(s.error){$('report').textContent='FAILED\n'+s.error;$('stage').textContent='Test failed: '+s.error;}
 if(s.result){
  $('report').textContent=JSON.stringify(s.result,null,2);
  $('videoPanel').hidden=false;
  if(!$('video').src){$('video').src='/api/video?run='+Date.now();$('video').load();}
 }
}
async function refresh(){
 try{const r=await fetch('/api/state',{cache:'no-store'});const s=await r.json();render(s);
  if(!s.worker_active&&!['queued','running','cancelling'].includes(s.state)&&poll){clearInterval(poll);poll=null;}
 }catch(e){$('stage').textContent='Status connection lost: '+e.message;}
}
function updateDuration(){const f=Math.max(0,Number($('frames').value)||0);$('duration').textContent=f+' frames · '+(f/24).toFixed(2)+' seconds at 24 FPS';}
function updateResolution(){$('resolution').textContent=($('width').value||'—')+' × '+($('height').value||'—');}
function updateSeed(){$('seedDisplay').textContent=$('seed').value==='-1'?'Random':($('seed').value||'—');}
function updateAttention(){$('attentionDisplay').textContent=$('sparseBudget').value==='1'?'Fixed · Dense (100%)':'Fixed · '+(Number($('sparseBudget').value)*100)+'% sparse';}
function showRunError(message){const box=$('validationError');box.textContent=message;box.hidden=false;}
inputIds.forEach(id=>$(id).addEventListener('input',persistInputs));
function clearSelectedImage(which){
 const first=which==='first',input=$(first?'imageInput':'lastImageInput'),preview=$(first?'imagePreview':'lastImagePreview'),thumb=$(first?'imageThumb':'lastImageThumb');
 if(first)rememberedImageData=null;else rememberedLastImageData=null;
 input.value='';preview.removeAttribute('src');thumb.hidden=true;persistInputs();
}
async function loadSelectedImage(file,which){
 const first=which==='first',preview=$(first?'imagePreview':'lastImagePreview'),thumb=$(first?'imageThumb':'lastImageThumb');
 if(!file){clearSelectedImage(which);return;}
 try{
  let data;
  if(file.size<=1200000){data=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(String(reader.result));reader.onerror=()=>reject(new Error('Image file could not be read.'));reader.readAsDataURL(file);});}
  else{const bitmap=await createImageBitmap(file);try{const scale=Math.min(1,1600/Math.max(bitmap.width,bitmap.height));const canvas=document.createElement('canvas');canvas.width=Math.max(1,Math.round(bitmap.width*scale));canvas.height=Math.max(1,Math.round(bitmap.height*scale));canvas.getContext('2d').drawImage(bitmap,0,0,canvas.width,canvas.height);data=canvas.toDataURL('image/webp',0.82);}finally{bitmap.close();}}
  if(first)rememberedImageData=data;else rememberedLastImageData=data;
  preview.src=data;thumb.hidden=false;persistInputs();
 }catch(e){$('report').textContent='Could not load the selected image: '+e.message;}
}
$('removeImage').addEventListener('click',()=>clearSelectedImage('first'));
$('removeLastImage').addEventListener('click',()=>clearSelectedImage('last'));
$('imageInput').addEventListener('change',()=>loadSelectedImage($('imageInput').files[0],'first'));
$('lastImageInput').addEventListener('change',()=>loadSelectedImage($('lastImageInput').files[0],'last'));
restoreInputs();$('frames').addEventListener('input',updateDuration);$('width').addEventListener('input',updateResolution);$('height').addEventListener('input',updateResolution);$('seed').addEventListener('input',updateSeed);updateDuration();updateResolution();updateSeed();updateAttention();
$('sparseBudget').addEventListener('change',updateAttention);
$('run').onclick=async()=>{
 const imageData=rememberedImageData,lastImageData=rememberedLastImageData,mode=(imageData||lastImageData)?'FL2VA':'T2V';
 const width=Number($('width').value),height=Number($('height').value),frames=Number($('frames').value),steps=Number($('steps').value),seed=Number($('seed').value),sparseBudget=Number($('sparseBudget').value),videoShift=Number($('videoShift').value),audioShift=Number($('audioShift').value),turboStrength=Number($('turboStrength').value),turboPath=$('turboPath').value.trim(),mysticStrength=Number($('mysticStrength').value),mysticPath=$('mysticPath').value.trim();
 persistInputs();
 if(!Number.isInteger(width)||width<32||width%32!==0||!Number.isInteger(height)||height<32||height%32!==0){showRunError('Invalid resolution: width and height must each be whole numbers, at least 32, and multiples of 32.');return;}
 if(!Number.isInteger(seed)||seed< -1){showRunError('Seed must be -1 (random) or a whole number greater than or equal to 0.');return;}
 if(!Number.isInteger(frames)||frames<5||(frames-5)%17!==0){showRunError('Frames must be 5 + 17*n (5, 22, 39, 56, …).');return;}
 if(!Number.isInteger(steps)||steps<1){showRunError('Enter a whole step count greater than 0.');return;}
 if(![0.15,0.20,0.25,0.30,0.40,0.50,1.00].includes(sparseBudget)){showRunError('Select a supported sparse attention budget.');return;}
 if(!Number.isFinite(videoShift)||videoShift<0||!Number.isFinite(audioShift)||audioShift<0){showRunError('Video and audio shifts must be finite, non-negative numbers.');return;}
 if(!Number.isFinite(turboStrength)||turboStrength<0){showRunError('Turbo strength must be a non-negative number.');return;}
 if(!Number.isFinite(mysticStrength)||mysticStrength<0){showRunError('Mystic-V5 strength must be a non-negative number.');return;}
 $('validationError').hidden=true;$('validationError').textContent='';$('report').textContent='';$('videoPanel').hidden=true;$('video').removeAttribute('src');$('video').load();
 try{
  const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,image_data_url:imageData,last_image_data_url:lastImageData,prompt:$('prompt').value,width,height,frames,steps,seed,video_shift:videoShift,audio_shift:audioShift,turbo_lora_path:turboPath,turbo_lora_strength:turboStrength,mystic_lora_path:mysticPath,mystic_lora_strength:mysticStrength,sparse_video_budget:sparseBudget})});
  const d=await r.json();if(!r.ok)throw Error(d.error||'Could not start test');
  await refresh();if(!poll)poll=setInterval(refresh,1000);
 }catch(e){showRunError('FAILED: '+e.message);}
};
$('cancel').onclick=async()=>{try{await fetch('/api/cancel',{method:'POST'});await refresh();}catch(e){}};
refresh();

</script></body></html>"""


def _run_test(prompt: str, width: int, height: int, frames: int, steps: int, seed: int, video_shift: float, audio_shift: float, turbo_lora_path: str, turbo_lora_strength: float, mystic_lora_path: str, mystic_lora_strength: float, sparse_video_budget: float, mode: str, image_path: str | None, last_image_path: str | None) -> None:
    global _active_pipeline
    started = time.perf_counter()
    pipeline = None
    actual_seed = secrets.randbelow(2**32) if seed == -1 else seed

    def on_progress(done: int, total: int) -> None:
        with _lock:
            _state.update(
                completed=int(done),
                total=int(total),
                elapsed_seconds=time.perf_counter() - started,
            )

    def on_stage(value: str) -> None:
        with _lock:
            _state.update(
                stage=str(value),
                elapsed_seconds=time.perf_counter() - started,
            )

    try:
        pipeline = H3Pipeline(
            model_path=Q4_MODEL_PATH,
            qwen_path=SETTINGS.qwen_model_path,
            clip_projection_path=SETTINGS.clip_projection_path,
            video_vae_path=SETTINGS.video_vae_path,
            audio_vae_path=SETTINGS.audio_vae_path,
            output_dir=SETTINGS.output_dir,
            qwen_gpu_layers=SETTINGS.qwen_gpu_layers,
        )
        with _lock:
            _active_pipeline = pipeline
            _state.update(
                state="running",
                stage="Checking Kitchen INT8 sparse backend",
                completed=0,
                total=50,
                started=started,
                elapsed_seconds=0.0,
                result=None,
                error=None,
            )

        pipeline.reset_cancel()
        preflight = smoke_test()
        if isinstance(preflight, dict) and preflight.get("passed") is False:
            raise RuntimeError("Kitchen INT8 sparse preflight failed.")

        on_stage("Loading Q4_K FL2VA checkpoint and encoding prompt")
        result = pipeline.generate(
            prompt=prompt,
            image_path=image_path,
            last_image_path=last_image_path,
            width=width,
            height=height,
            frames=frames,
            fps=TEST_FPS,
            steps=steps,
            seed=actual_seed,
            video_shift=video_shift,
            audio_shift=audio_shift,
            sampler=TEST_SAMPLER,
            lora_path=turbo_lora_path or None,
            lora_strength=turbo_lora_strength,
            mystic_lora_path=mystic_lora_path or None,
            mystic_lora_strength=mystic_lora_strength,
            sparse_video_budget=sparse_video_budget,
            sparse_video_budget_fixed=False,
            profile_transformer=True,
            use_triton_attention=False,
            trim_working_set=True,
            trim_interval_blocks=10,
            keep_hidden_on_cuda=False,
            progress_callback=on_progress,
            stage_callback=on_stage,
        )
        wall_seconds = time.perf_counter() - started
        lora_summary = result.get("lora")
        adapter_summaries = lora_summary.get("adapters", {}) if isinstance(lora_summary, dict) else {}
        turbo_summary = adapter_summaries.get("turbo") if adapter_summaries else (lora_summary if turbo_lora_path else None)
        mystic_summary = adapter_summaries.get("mystic_v5") if adapter_summaries else (lora_summary if mystic_lora_path else None)
        report = {
            "status": "PASS",
            "model": str(Q4_MODEL_PATH),
            "format": "Q4_K",
            "test": {
                "mode": mode,
                "pipeline": "FL2VA",
                "width": width,
                "height": height,
                "frames": frames,
                "fps": TEST_FPS,
                "steps": steps,
                "sampler": TEST_SAMPLER,
                "video_shift": video_shift,
                "audio_shift": audio_shift,
                "seed": actual_seed,
            },
            "attention": f"Kitchen INT8 fixed sparse 64Q x 32KV · {sparse_video_budget * 100:g}%" if sparse_video_budget < 1 else "Kitchen INT8 fixed dense 64Q x 32KV",
            "attention_schedule": "fixed across every sampling step",
            "turbo_lora": turbo_summary,
            "mystic_v5_lora": mystic_summary,
            "sampler_seconds": result.get("elapsed_seconds"),
            "wall_seconds": round(wall_seconds, 2),
            "stream_memory": result.get("stream_memory"),
            "memory": result.get("memory"),
            "video": result.get("video_path"),
            "audio": result.get("audio_path"),
        }
        with _lock:
            _state.update(
                state="completed",
                stage=f"Q4_K {steps}-step generation completed",
                completed=50,
                total=50,
                elapsed_seconds=wall_seconds,
                result=report,
            )
    except Exception as exc:
        with _lock:
            cancelled = type(exc).__name__ == "GenerationCancelled"
            _state.update(
                state="cancelled" if cancelled else "error",
                stage="Test cancelled" if cancelled else "Test failed",
                error=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.perf_counter() - started,
            )
    finally:
        for temporary_image_path in (image_path, last_image_path):
            if temporary_image_path:
                try:
                    Path(temporary_image_path).unlink(missing_ok=True)
                except OSError:
                    pass
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                pass
        with _lock:
            _active_pipeline = None
            _state["worker_active"] = False


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/run")
def run_test():
    with _lock:
        if _state["worker_active"] or _state["state"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A Q4_K test is already running."}), 409
    if not Q4_MODEL_PATH.is_file():
        return jsonify({"error": f"Q4_K model not found: {Q4_MODEL_PATH}"}), 400
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    mode = str(data.get("mode", "T2V")).upper()
    if mode not in {"T2V", "I2V", "FL2VA"}:
        return jsonify({"error": "Mode must be T2V or FL2VA."}), 400
    image_path = None
    last_image_path = None
    image_data_url = data.get("image_data_url", data.get("first_image_data_url"))
    last_image_data_url = data.get("last_image_data_url")
    # The browser sends JavaScript null when an optional image is not selected.
    # Do not stringify it: "None" is truthy and gets mistaken for a data URL.
    if image_data_url is None:
        image_data_url = ""
    if last_image_data_url is None:
        last_image_data_url = ""
    if not isinstance(image_data_url, str) or not isinstance(last_image_data_url, str):
        return jsonify({"error": "Reference images must be valid image data URLs."}), 400
    image_data_url = image_data_url.strip()
    last_image_data_url = last_image_data_url.strip()
    if not prompt:
        if image_path:
            Path(image_path).unlink(missing_ok=True)
        return jsonify({"error": "Enter a prompt."}), 400
    raw_width = data.get("width", 480)
    raw_height = data.get("height", 480)
    raw_frames = data.get("frames", TEST_FRAMES)
    raw_steps = data.get("steps", TEST_STEPS)
    raw_seed = data.get("seed", TEST_SEED)
    raw_sparse_budget = data.get("sparse_video_budget", 0.30)
    try:
        width = int(raw_width)
        height = int(raw_height)
        frames = int(raw_frames)
        steps = int(raw_steps)
        seed = int(raw_seed)
        sparse_video_budget = float(raw_sparse_budget)
        if any(isinstance(v, bool) for v in (raw_width, raw_height, raw_frames, raw_steps, raw_seed)):
            raise ValueError("Boolean values are not valid counts.")
        if any(float(raw) != parsed for raw, parsed in ((raw_width,width),(raw_height,height),(raw_frames,frames),(raw_steps,steps),(raw_seed,seed))):
            raise ValueError("Counts must be whole numbers.")
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Width, height, frames, steps and seed must be whole numbers."}), 400
    if sparse_video_budget not in {0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0}:
        return jsonify({"error": "Unsupported sparse attention budget."}), 400
    if width < 32 or width % 32 != 0 or height < 32 or height % 32 != 0:
        return jsonify({"error": "Width and height must be multiples of 32 (minimum 32)."}), 400
    if seed < -1:
        return jsonify({"error": "Seed must be -1 (random) or greater than or equal to 0."}), 400
    if frames < 5 or (frames - 5) % 17 != 0:
        return jsonify({"error": "Frames must be 5 + 17*n (5, 22, 39, 56, ...)."}), 400
    if steps < 1:
        return jsonify({"error": "Steps must be greater than 0."}), 400
    try:
        video_shift = float(data.get("video_shift", 12.0))
        audio_shift = float(data.get("audio_shift", 3.0))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Video and audio shifts must be numeric."}), 400
    if not math.isfinite(video_shift) or video_shift < 0 or not math.isfinite(audio_shift) or audio_shift < 0:
        return jsonify({"error": "Video and audio shifts must be finite and non-negative."}), 400
    turbo_lora_path = str(data.get("turbo_lora_path", "")).strip()
    try:
        turbo_lora_strength = float(data.get("turbo_lora_strength", 1.0))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Turbo LoRA strength must be numeric."}), 400
    if not math.isfinite(turbo_lora_strength) or turbo_lora_strength < 0:
        return jsonify({"error": "Turbo LoRA strength must be finite and nonnegative."}), 400
    if turbo_lora_path and not Path(turbo_lora_path).expanduser().is_file():
        return jsonify({"error": f"FL2VA Turbo LoRA not found: {turbo_lora_path}"}), 400
    mystic_lora_path = str(data.get("mystic_lora_path", "")).strip()
    try:
        mystic_lora_strength = float(data.get("mystic_lora_strength", 0.9))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Mystic-V5 LoRA strength must be numeric."}), 400
    if not math.isfinite(mystic_lora_strength) or mystic_lora_strength < 0:
        return jsonify({"error": "Mystic-V5 LoRA strength must be finite and nonnegative."}), 400
    if mystic_lora_path and not Path(mystic_lora_path).expanduser().is_file():
        return jsonify({"error": f"Mystic-V5 LoRA not found: {mystic_lora_path}"}), 400
    def save_reference_image(data_url: str, prefix: str) -> str:
        header, encoded = data_url.split(",", 1)
        mime = header.split(";", 1)[0].replace("data:", "")
        suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[mime]
        image_bytes = base64.b64decode(encoded, validate=True)
        if not image_bytes or len(image_bytes) > 20 * 1024 * 1024:
            raise ValueError("Image must be between 1 byte and 20 MiB.")
        with tempfile.NamedTemporaryFile(prefix=prefix, suffix=suffix, delete=False) as image_file:
            image_file.write(image_bytes)
            return image_file.name

    try:
        if image_data_url:
            image_path = save_reference_image(image_data_url, "h3_first_frame_")
        if last_image_data_url:
            last_image_path = save_reference_image(last_image_data_url, "h3_last_frame_")
        if mode == "I2V" and not image_path:
            raise ValueError("I2V requires a first-frame image.")
        # Frame images are optional: no images means T2V; either endpoint
        # (or both) means FL2VA conditioning.
        mode = "FL2VA" if (image_path or last_image_path) else "T2V"
    except (ValueError, KeyError, binascii.Error) as exc:
        for temporary_image_path in (image_path, last_image_path):
            if temporary_image_path:
                Path(temporary_image_path).unlink(missing_ok=True)
        return jsonify({"error": f"Invalid reference image: {exc}"}), 400
    with _lock:
        _state.update(
            state="queued",
            worker_active=True,
            stage="Queued",
            completed=0,
            total=50,
            started=None,
            elapsed_seconds=0.0,
            result=None,
            error=None,
        )
    try:
        threading.Thread(
        target=_run_test,
        args=(prompt, width, height, frames, steps, seed, video_shift, audio_shift, turbo_lora_path, turbo_lora_strength, mystic_lora_path, mystic_lora_strength, sparse_video_budget, mode, image_path, last_image_path),
        daemon=True,
        name="h3-q4k-sampler-test",
        ).start()
    except Exception:
        for temporary_image_path in (image_path, last_image_path):
            if temporary_image_path:
                Path(temporary_image_path).unlink(missing_ok=True)
        with _lock:
            _state["worker_active"] = False
            _state["state"] = "error"
            _state["error"] = "Could not start the test worker."
        raise
    return jsonify({"state": "queued"}), 202


@app.get("/api/state")
def api_state():
    with _lock:
        state = dict(_state)
        state.pop("started", None)
        if state["state"] in {"running", "cancelling"} and _state["started"] is not None:
            state["elapsed_seconds"] = time.perf_counter() - _state["started"]
        return jsonify(state)


@app.post("/api/cancel")
def cancel():
    with _lock:
        pipeline = _active_pipeline
        if pipeline is None:
            return jsonify({"accepted": False, "error": "No active test."}), 409
        _state["state"] = "cancelling"
    pipeline.cancel()
    return jsonify({"accepted": True})


@app.get("/api/video")
def video_file():
    with _lock:
        result = _state.get("result")
        path = result.get("video") if result else None
    if not path or not Path(path).is_file():
        return jsonify({"error": "No Q4_K test video is available."}), 404
    return send_file(path, mimetype="video/mp4")


if __name__ == "__main__":
    if "Q3_K" not in SETTINGS.model_path.name:
        raise RuntimeError("SETTINGS.model_path must identify the Q3_K FL2VA checkpoint.")
    print("H3 Q4_K sampler test: http://127.0.0.1:7873", flush=True)
    app.run(host="127.0.0.1", port=7873, debug=False, threaded=True)
