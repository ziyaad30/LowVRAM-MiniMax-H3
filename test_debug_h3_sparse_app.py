"""Isolated MiniMax H3 FL2VA attention-backend benchmark. Run: python test_debug_h3_sparse_app.py"""
from __future__ import annotations
import threading,time,uuid
from pathlib import Path
from flask import Flask,jsonify,render_template_string,request,send_file
from werkzeug.utils import secure_filename
from management.settings import SETTINGS
from engine.pipeline import H3Pipeline
from engine.h3_sparse_native.attention import smoke_test

app=Flask(__name__);lock=threading.RLock()
upload_dir=Path(SETTINGS.output_dir)/"sparse_test_uploads";upload_dir.mkdir(parents=True,exist_ok=True)
selected_image=None;active_pipeline=None
state={"state":"idle","stage":"Waiting","completed":0,"total":0,"started":None,
"elapsed_seconds":0.0,"result":None,"error":None,"video_path":None,"audio_path":None}

PAGE=r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax H3 · Attention benchmark</title><style>
body{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:24px auto;padding:0 18px;max-width:1000px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:18px;margin:14px 0}
label{display:inline-block;margin:7px 12px 7px 0}input,select,textarea{margin:5px;padding:8px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}
textarea{width:min(95%,760px);height:86px}button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:10px 16px;font-weight:700;cursor:pointer;margin:5px}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}video{width:100%;max-height:440px;background:#000}audio{width:100%}
.muted{color:#9aabc0}.track{height:12px;background:#293647;border-radius:99px;overflow:hidden}.fill{height:100%;width:0;background:#7c9cff}
#preview{display:block;max-width:280px;max-height:220px;margin:10px 0;border-radius:8px}.hidden{display:none}
</style></head><body><h1>MiniMax H3 · FL2VA attention benchmark</h1>
<p class="muted">Isolated backend comparison for the same joint video+audio FL2VA generation: dense streamed reference, full-context Triton attention, or Kitchen INT8 sparse 64Q × 32KV. Keep prompt, resolution, frames, seed, sampler, steps and LoRAs identical between runs. Sparse attention is approximate and may change quality; its first run downloads and SHA-1 verifies the pinned Windows DLL.</p>
<div class="panel"><h2>Generation</h2><form id="run">
<label>Prompt<br><textarea name="prompt" required>A cinematic close-up of a musician playing piano in a warmly lit room, natural performance and synchronized sound.</textarea></label><br>
<label>Width <input name="width" type="number" value="480" min="32" step="32"></label><label>Height <input name="height" type="number" value="480" min="32" step="32"></label>
<label>Frames <input name="frames" type="number" value="39" min="5" step="17"></label><br>
<label>Steps <input name="steps" type="number" value="4" min="1"></label><label>Seed <input name="seed" type="number" value="42"></label>
<label>FPS <input name="fps" type="number" value="24" min="1"></label>
<label>Sampler <select name="sampler"><option value="euler" selected>Euler</option><option value="res_multistep">RES multistep</option></select></label>
<label>Attention backend <select name="attention_backend"><option value="dense" selected>Dense streamed · reference</option><option value="triton">Triton streamed · full context</option><option value="sparse">Kitchen INT8 sparse · approximate</option></select></label><br>
<label>Video attention budget <select name="budget"><option value="0.15">15%</option><option value="0.20">20%</option><option value="0.30" selected>30% · recommended test point</option><option value="0.40">40%</option><option value="0.50">50%</option><option value="0.70">70%</option></select></label>
<p class="muted">Budget applies only to Kitchen sparse mode. Its schedule ramps from 68.33% toward the selected budget over up to 8 denoising evaluations. Dense and Triton retain full context.</p>
<label>Turbo LoRA path <input name="lora_path" size="54" placeholder="Optional .safetensors path"></label><label>Strength <input name="lora_strength" type="number" value="1" step="0.05"></label><br>
<label>Mystic LoRA path <input name="mystic_lora_path" size="54" placeholder="Optional .safetensors path"></label><label>Strength <input name="mystic_lora_strength" type="number" value="0.9" step="0.05"></label>
<div><strong>Optional first-frame image (I2V)</strong><br><input id="imageFile" type="file" accept="image/png,image/jpeg,image/webp">
<button id="removeImage" type="button" disabled>Remove image</button><img id="preview" class="hidden" alt="First-frame preview">
<input type="hidden" name="image_path" id="imagePath"></div>
<button id="start" type="submit">Run FL2VA benchmark</button><button id="cancel" type="button" disabled>Cancel</button></form>
<p id="status" class="muted">Waiting.</p><div class="track"><div id="fill" class="fill"></div></div>
<p class="muted"><span id="stage">Ready</span> · <span id="progress">0 / 0 blocks</span> · <span id="elapsed">00:00:00</span></p></div>
<div class="panel"><h2>Runtime / native preflight</h2><pre id="runtime">Checking...</pre></div>
<div class="panel"><h2>Result and memory report</h2><pre id="report">No run yet.</pre></div>
<div class="panel"><h2>Generated video</h2><video id="video" controls playsinline hidden></video><h3>Generated audio</h3><audio id="audio" controls hidden></audio></div>
<script>
const form=document.getElementById('run'),start=document.getElementById('start'),cancel=document.getElementById('cancel'),statusEl=document.getElementById('status');
const report=document.getElementById('report'),video=document.getElementById('video'),audio=document.getElementById('audio'),fill=document.getElementById('fill');
const stage=document.getElementById('stage'),progress=document.getElementById('progress'),elapsed=document.getElementById('elapsed');
const imageFile=document.getElementById('imageFile'),preview=document.getElementById('preview'),imagePath=document.getElementById('imagePath'),removeImage=document.getElementById('removeImage');let poll=null;
const clock=s=>{s=Math.max(0,Math.floor(s||0));return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':')};
async function refresh(){const r=await fetch('/api/state'),s=await r.json();stage.textContent=s.stage||s.state;progress.textContent=(s.completed||0)+' / '+(s.total||0)+' blocks';elapsed.textContent=clock(s.elapsed_seconds);fill.style.width=(s.total?Math.min(100,100*s.completed/s.total):0)+'%';statusEl.textContent=s.state+(s.error?' · '+s.error:'');const active=['queued','running','cancelling'].includes(s.state);start.disabled=active;cancel.disabled=!active;if(s.result){report.textContent=JSON.stringify(s.result,null,2);video.src='/api/video?'+Date.now();video.hidden=false;audio.src='/api/audio?'+Date.now();audio.hidden=false;}if(s.error)report.textContent=s.error;if(!active&&poll){clearInterval(poll);poll=null;}}
imageFile.addEventListener('change',async()=>{const f=imageFile.files[0];if(!f)return;const d=new FormData();d.append('image',f);statusEl.textContent='Uploading first-frame image...';const r=await fetch('/api/upload-image',{method:'POST',body:d}),x=await r.json();if(!r.ok){statusEl.textContent=x.error||'Upload failed';return;}imagePath.value=x.path;preview.src=x.url;preview.classList.remove('hidden');removeImage.disabled=false;statusEl.textContent='First-frame image ready.';});
removeImage.addEventListener('click',async()=>{await fetch('/api/clear-image',{method:'POST'});imagePath.value='';preview.removeAttribute('src');preview.classList.add('hidden');imageFile.value='';removeImage.disabled=true;});
form.addEventListener('submit',async e=>{e.preventDefault();report.textContent='Starting...';video.hidden=true;audio.hidden=true;const d=Object.fromEntries(new FormData(form).entries());const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)}),x=await r.json();if(!r.ok){statusEl.textContent=x.error||'Could not start';return;}if(poll)clearInterval(poll);poll=setInterval(refresh,1000);refresh();});
cancel.addEventListener('click',async()=>{await fetch('/api/cancel',{method:'POST'});refresh();});
fetch('/api/runtime').then(r=>r.json()).then(x=>document.getElementById('runtime').textContent=JSON.stringify(x,null,2)).catch(e=>document.getElementById('runtime').textContent=String(e));
</script></body></html>"""

def _run_job(args):
    global active_pipeline
    started=time.perf_counter()
    pipeline=H3Pipeline(model_path=SETTINGS.model_path,qwen_path=SETTINGS.qwen_model_path,
      clip_projection_path=SETTINGS.clip_projection_path,video_vae_path=SETTINGS.video_vae_path,
      audio_vae_path=SETTINGS.audio_vae_path,output_dir=SETTINGS.output_dir,qwen_gpu_layers=SETTINGS.qwen_gpu_layers)
    with lock: active_pipeline=pipeline;state.update(state="running",stage="Checking native SM75 sparse kernel",started=started)
    def progress(done,total):
        with lock: state.update(stage="Transformer blocks",completed=int(done),total=int(total),elapsed_seconds=time.perf_counter()-started)
    def stage_cb(value):
        with lock: state.update(stage=str(value),elapsed_seconds=time.perf_counter()-started)
    try:
        backend=args["attention_backend"]
        native=None
        use_triton=(backend=="triton")
        sparse_budget=None
        if backend=="sparse":
            native=smoke_test()
            sparse_budget=args["budget"]
        elif backend=="triton":
            from engine.h3_transformer_ops import validate_triton_attention
            native=validate_triton_attention()
        result=pipeline.generate(prompt=args["prompt"],width=args["width"],height=args["height"],frames=args["frames"],
          fps=args["fps"],steps=args["steps"],seed=args["seed"],sampler=args["sampler"],image_path=args["image_path"] or None,
          sparse_video_budget=sparse_budget,trim_working_set=True,trim_interval_blocks=10,keep_hidden_on_cuda=False,
          use_triton_attention=use_triton,lora_path=args["lora_path"] or None,lora_strength=args["lora_strength"],
          mystic_lora_path=args["mystic_lora_path"] or None,mystic_lora_strength=args["mystic_lora_strength"],
          progress_callback=progress,stage_callback=stage_cb)
        with lock:
          state.update(state="completed",stage="Complete",result={"attention_backend":{
              "dense":"Dense streamed full-context reference",
              "triton":"Triton streamed full-context",
              "sparse":"Kitchen INT8 sparse 64Q x 32KV",
            }[backend],
            "backend_preflight":native,
            "video_attention_budget":args["budget"] if backend=="sparse" else None,
            "schedule":"68.33% early ramp to target across up to 8 evaluations" if backend=="sparse" else "Full context; no sparse schedule",
            "sampler_seconds":result.get("elapsed_seconds"),"wall_seconds":round(time.perf_counter()-started,2),
            "dimensions":f'{result.get("width")}x{result.get("height")}',"frames":result.get("frames"),"steps":result.get("steps"),
            "video_latent_shape":result.get("video_latent_shape"),"audio_latent_shape":result.get("audio_latent_shape"),
            "cuda_memory":result.get("cuda_memory"),"host_memory":result.get("host_memory"),
            "stream_memory":result.get("stream_memory"),"memory":result.get("memory"),"lora":result.get("lora")},
            video_path=result["video_path"],audio_path=result["audio_path"],elapsed_seconds=time.perf_counter()-started)
    except Exception as exc:
        with lock: state.update(state="error",stage="Failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=time.perf_counter()-started)
    finally:
        try:pipeline.close()
        except Exception:pass
        with lock:active_pipeline=None

@app.get("/")
def index():return render_template_string(PAGE)

@app.get("/api/runtime")
def runtime():
    import torch
    return jsonify({"torch":torch.__version__,"cuda":torch.cuda.is_available(),
      "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      "capability":list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
      "native_kernel":"downloaded and SHA-1 verified only when sparse backend is selected","available_backends":["dense streamed","Triton streamed","Kitchen INT8 sparse 64Q x 32KV"]})

@app.post("/api/upload-image")
def upload_image():
    global selected_image
    f=request.files.get("image")
    if f is None or not f.filename:return jsonify({"error":"Choose an image file."}),400
    suffix=Path(secure_filename(f.filename)).suffix.lower()
    if suffix not in {".png",".jpg",".jpeg",".webp"}:return jsonify({"error":"Use PNG, JPG, JPEG, or WEBP."}),400
    with lock:
        if selected_image and selected_image.exists():selected_image.unlink(missing_ok=True)
        selected_image=upload_dir/(uuid.uuid4().hex+suffix);f.save(selected_image)
    return jsonify({"path":str(selected_image),"url":"/api/image/"+selected_image.name})

@app.get("/api/image/<name>")
def image_preview(name):
    path=upload_dir/Path(name).name
    if not path.is_file():return jsonify({"error":"Image not found."}),404
    return send_file(path)

@app.post("/api/clear-image")
def clear_image():
    global selected_image
    with lock:
        if selected_image and selected_image.exists():selected_image.unlink(missing_ok=True)
        selected_image=None
    return jsonify({"cleared":True})

@app.post("/api/run")
def run():
    d=request.get_json(silent=True) or {}
    try:
        args={"prompt":str(d.get("prompt","")).strip(),"width":int(d.get("width",480)),"height":int(d.get("height",480)),
          "frames":int(d.get("frames",39)),"steps":int(d.get("steps",4)),"seed":int(d.get("seed",42)),
          "fps":float(d.get("fps",24)),"sampler":str(d.get("sampler","euler")),"attention_backend":str(d.get("attention_backend","dense")),"budget":float(d.get("budget",.30)),
          "image_path":str(d.get("image_path","")).strip(),"lora_path":str(d.get("lora_path","")).strip(),
          "lora_strength":float(d.get("lora_strength",1)),"mystic_lora_path":str(d.get("mystic_lora_path","")).strip(),
          "mystic_lora_strength":float(d.get("mystic_lora_strength",.9))}
        if not args["prompt"]:raise ValueError("Enter a prompt.")
        if args["width"]<32 or args["height"]<32 or args["width"]%32 or args["height"]%32:raise ValueError("Width and height must be multiples of 32.")
        if args["frames"]<5 or (args["frames"]-5)%17:raise ValueError("Frames must be 5 + 17*n (5, 22, 39, ...).")
        if args["steps"]<1 or args["fps"]<=0:raise ValueError("Steps and FPS must be positive.")
        if args["sampler"] not in {"euler","res_multistep"}:raise ValueError("Unsupported sampler.")
        if args["attention_backend"] not in {"dense","triton","sparse"}:raise ValueError("Unsupported attention backend.")
        if not .05<=args["budget"]<=1:raise ValueError("Budget must be between 0.05 and 1.0.")
        if args["image_path"] and (not selected_image or str(selected_image)!=args["image_path"] or not Path(args["image_path"]).is_file()):
            raise ValueError("Selected first-frame image is unavailable; upload it again.")
        with lock:
            if state["state"] in {"queued","running","cancelling"}:raise RuntimeError("A test is already running.")
            state.update(state="queued",stage="Queued",completed=0,total=0,started=None,elapsed_seconds=0.0,result=None,error=None,video_path=None,audio_path=None)
        threading.Thread(target=_run_job,args=(args,),daemon=True,name="h3-kitchen-sparse-test").start()
        return jsonify({"state":"queued"})
    except Exception as exc:return jsonify({"error":f"{type(exc).__name__}: {exc}"}),400

@app.get("/api/state")
def get_state():
    with lock:
        out=dict(state);out.pop("started",None);out.pop("video_path",None);out.pop("audio_path",None)
        if out["state"] in {"running","cancelling"} and state["started"] is not None:out["elapsed_seconds"]=time.perf_counter()-state["started"]
    return jsonify(out)

@app.post("/api/cancel")
def cancel():
    with lock:
        p=active_pipeline
        if p is None:return jsonify({"accepted":False,"error":"No active test."}),409
        state["state"]="cancelling"
    p.cancel();return jsonify({"accepted":True})

@app.get("/api/video")
def video_file():
    with lock:path=state.get("video_path")
    if not path or not Path(path).is_file():return jsonify({"error":"No generated video."}),404
    return send_file(path,mimetype="video/mp4")

@app.get("/api/audio")
def audio_file():
    with lock:path=state.get("audio_path")
    if not path or not Path(path).is_file():return jsonify({"error":"No generated audio."}),404
    return send_file(path,mimetype="audio/wav")

if __name__=="__main__":app.run(host="127.0.0.1",port=7865,debug=False,threaded=True)
