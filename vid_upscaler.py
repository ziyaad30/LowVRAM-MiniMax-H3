from __future__ import annotations
import os, time, uuid, threading, subprocess, urllib.request
from pathlib import Path
import cv2
import torch
from flask import Flask, jsonify, request, render_template_string, send_file
from werkzeug.utils import secure_filename

ROOT=Path(__file__).resolve().parent
UPLOADS=ROOT/"video_uploads"; OUTPUTS=ROOT/"restored_videos"
MODELS=ROOT/"models"; GF_DIR=MODELS/"gfpgan"; RE_DIR=MODELS/"realesrgan"
for p in (UPLOADS,OUTPUTS,GF_DIR,RE_DIR): p.mkdir(parents=True,exist_ok=True)
GF_PATH=GF_DIR/"GFPGANv1.4.pth"
RE_PATH=RE_DIR/"RealESRGAN_x2plus.pth"
GF_URL="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
RE_URL="https://huggingface.co/dtarnow/UPscaler/resolve/main/RealESRGAN_x2plus.pth"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
REALESRGAN_TILE=128
EXTS={".mp4",".mov",".mkv",".avi",".webm",".m4v"}
app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=4*1024*1024*1024
LOCK=threading.Lock()
JOB={"running":False,"status":"Ready","progress":0,"current":0,"total":0,"elapsed":0,"eta":None,"fps":0,"output":None,"error":None,"cancel":False}
START=0.0

def state(**kw):
    with LOCK:
        JOB.update(kw)
        if JOB["running"] and START:
            elapsed=time.time()-START; JOB["elapsed"]=round(elapsed,1)
            n,total=JOB["current"],JOB["total"]
            if n and total>n:
                rate=n/max(elapsed,.001); JOB["fps"]=round(rate,2); JOB["eta"]=round((total-n)/max(rate,.001),1)
            elif total and n>=total: JOB["eta"]=0

def status_copy():
    with LOCK: return dict(JOB)

def download(path,url):
    if path.exists() and path.stat().st_size>1_000_000: return
    state(status="Downloading "+path.name+"…")
    tmp=path.with_suffix(path.suffix+".download")
    urllib.request.urlretrieve(url,tmp); tmp.replace(path)

def make_restorer(mode):
    from gfpgan import GFPGANer
    download(GF_PATH,GF_URL)
    bg=None; scale=1
    if mode=="combined":
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        download(RE_PATH,RE_URL)
        net=RRDBNet(num_in_ch=3,num_out_ch=3,num_feat=64,num_block=23,num_grow_ch=32,scale=2)
        bg=RealESRGANer(scale=2,model_path=str(RE_PATH),model=net,tile=REALESRGAN_TILE,tile_pad=10,pre_pad=0,half=(DEVICE=="cuda"),device=DEVICE)
        scale=2
    return GFPGANer(model_path=str(GF_PATH),upscale=scale,arch="clean",channel_multiplier=2,bg_upsampler=bg,device=DEVICE)

def worker(source,mode):
    global START
    cap=writer=None; silent=None; final=None
    try:
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened(): raise RuntimeError("Could not open the selected video.")
        fps=cap.get(cv2.CAP_PROP_FPS) or 24.0
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if min(w,h,total)<=0: raise RuntimeError("Could not read valid video dimensions or frame count.")
        jid=uuid.uuid4().hex[:6]
        suffix="_gfpgan" if mode=="gfpgan" else "_gfpgan_realesrgan"
        final=OUTPUTS/(source.stem+suffix+"_"+jid+".mp4")
        silent=OUTPUTS/(source.stem+"_"+jid+"_silent.mp4")
        state(status="Loading restoration models…",total=total,current=0,progress=0,output=None,error=None)
        restorer=make_restorer(mode)
        ow,oh=(w*2,h*2) if mode=="combined" else (w,h)
        writer=cv2.VideoWriter(str(silent),cv2.VideoWriter_fourcc(*"mp4v"),fps,(ow,oh))
        if not writer.isOpened(): raise RuntimeError("Could not create temporary video.")
        START=time.time(); state(status="Restoring frames…",running=True)
        done=0
        while True:
            with LOCK: cancel=JOB["cancel"]
            if cancel: raise InterruptedError("Restoration cancelled.")
            ok,frame=cap.read()
            if not ok: break
            _,_,restored=restorer.enhance(frame,has_aligned=False,only_center_face=False,paste_back=True,weight=0.5)
            if restored is None: restored=frame
            if restored.shape[1]!=ow or restored.shape[0]!=oh:
                restored=cv2.resize(restored,(ow,oh),interpolation=cv2.INTER_CUBIC)
            writer.write(restored); done+=1
            if done%2==0 or done==total:
                state(current=done,progress=round(done/total*100,1),status="Restoring frame {:,} of {:,}…".format(done,total))
        writer.release(); writer=None; cap.release(); cap=None
        state(status="Reattaching original audio…")
        cmd=["ffmpeg","-y","-i",str(silent),"-i",str(source),"-map","0:v:0","-map","1:a?","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-c:a","copy","-shortest","-movflags","+faststart",str(final)]
        res=subprocess.run(cmd,capture_output=True,text=True)
        if res.returncode: raise RuntimeError("FFmpeg failed: "+(res.stderr or "")[-1200:])
        silent.unlink(missing_ok=True)
        state(running=False,status="Restoration complete",progress=100,current=done,total=total,eta=0,output=final.name,error=None)
    except InterruptedError as e: state(running=False,status="Cancelled",error=str(e),eta=None)
    except Exception as e: state(running=False,status="Failed",error=type(e).__name__+": "+str(e),eta=None)
    finally:
        if cap is not None: cap.release()
        if writer is not None: writer.release()
        with LOCK: JOB["cancel"]=False
        if torch.cuda.is_available(): torch.cuda.empty_cache()

PAGE=r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Video Restore Studio</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#121a2d;--line:#26334c;--muted:#91a0ba;--text:#eef3ff;--accent:#8b7cff;--cyan:#55d6d0}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 20% 0%,#1b2850 0,transparent 42%),var(--bg);color:var(--text);font:15px/1.5 Inter,Segoe UI,Arial,sans-serif;min-height:100vh}
.wrap{max-width:1050px;margin:auto;padding:42px 24px 60px}.top{display:flex;align-items:center;gap:14px;margin-bottom:34px}.logo{width:46px;height:46px;border-radius:14px;background:linear-gradient(135deg,var(--accent),var(--cyan));display:grid;place-items:center;color:#08101f;font-size:22px;font-weight:900}.eyebrow{color:var(--cyan);font-size:11px;letter-spacing:2px;font-weight:800}.top h1{font-size:23px;margin:1px 0 0}.top p{margin:0;color:var(--muted);font-size:13px}
.grid{display:grid;grid-template-columns:1.05fr .95fr;gap:18px}.panel{background:linear-gradient(180deg,#151f35,#10182a);border:1px solid var(--line);border-radius:20px;padding:24px;box-shadow:0 18px 60px #0003}.panel h2{font-size:16px;margin:0 0 5px}.sub{color:var(--muted);font-size:13px;margin:0 0 22px}
.drop{border:1px dashed #53617e;border-radius:15px;padding:24px 18px;text-align:center;background:#0d1527}.drop:hover{border-color:var(--cyan)}.fileicon{font-size:28px;margin-bottom:6px}.drop strong{display:block}.drop small{color:var(--muted)}input[type=file]{display:none}.pick{display:inline-block;margin-top:14px;padding:9px 16px;border:1px solid #53617e;border-radius:9px;cursor:pointer;font-weight:700;font-size:13px}.filename{margin-top:12px;color:var(--cyan);font-size:12px;overflow-wrap:anywhere}
.modes{display:grid;gap:10px;margin-top:20px}.mode{display:flex;gap:12px;align-items:flex-start;border:1px solid var(--line);border-radius:13px;padding:14px;cursor:pointer;background:#10192b}.mode:has(input:checked){border-color:var(--accent);background:#1a2140}.mode input{accent-color:var(--accent);margin-top:4px}.mode b{display:block;font-size:14px}.mode small{color:var(--muted);font-size:12px}
.start{width:100%;border:0;border-radius:12px;padding:14px;margin-top:22px;background:linear-gradient(100deg,#8b7cff,#59d7d0);color:#07101d;font-size:14px;font-weight:900;cursor:pointer}.start:disabled{opacity:.45;cursor:not-allowed}
.status{display:flex;align-items:center;justify-content:space-between;gap:10px}.pill{border:1px solid var(--line);border-radius:99px;padding:5px 10px;color:var(--cyan);font-size:11px;font-weight:800}.statusline{color:var(--muted);font-size:13px;margin:18px 0}.bar{height:9px;background:#0a1120;border-radius:99px;overflow:hidden;border:1px solid #27334b}.fill{height:100%;width:0;background:linear-gradient(90deg,var(--accent),var(--cyan));border-radius:99px;transition:width .3s}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:18px}.stat{background:#0d1527;border:1px solid var(--line);border-radius:12px;padding:12px}.stat span{display:block;color:var(--muted);font-size:11px}.stat b{font-size:18px;font-variant-numeric:tabular-nums}
/* Compact live metrics: quieter labels, smaller values, tighter cards. */
.stats{gap:8px;margin-top:12px}.stat{min-width:0;padding:9px 10px;border-radius:10px}.stat span{font-size:9px;letter-spacing:.7px;font-weight:700}.stat b{display:block;margin-top:2px;font-size:15px;line-height:1.3;font-weight:650;overflow-wrap:anywhere}.stats:last-of-type .stat:last-child b{font-size:11px;line-height:1.35;color:#c5d1e5}
.error{color:#ff9aab;font-size:12px;white-space:pre-wrap;margin-top:15px}.result{display:none;margin-top:18px;padding:15px;border:1px solid #28645f;background:#102a2b;border-radius:13px}.result a{color:var(--cyan);font-weight:800;text-decoration:none}.result video{display:block;width:100%;max-height:520px;margin-top:14px;background:#05080e;border:1px solid var(--line);border-radius:10px}.hint{color:var(--muted);font-size:12px;margin-top:20px}.cancel{display:none;width:100%;margin-top:10px;background:transparent;border:1px solid #7d4356;color:#ff9aab;border-radius:10px;padding:10px;cursor:pointer}
@media(max-width:760px){.grid{grid-template-columns:1fr}.wrap{padding:25px 14px}.panel{padding:19px}}
</style></head><body><main class="wrap"><header class="top"><div class="logo">V</div><div><div class="eyebrow">LOW-VRAM TOOLKIT</div><h1>Video Restore Studio</h1><p>Face restoration and 2× video upscaling</p></div></header>
<div class="grid"><section class="panel"><h2>1. Choose your video</h2><p class="sub">Select a source video from your computer.</p>
<form id="form"><div class="drop" id="dropzone"><div class="fileicon">▣</div><strong>Drop a video here</strong><small>MP4, MOV, MKV, AVI, WEBM</small><br><label class="pick" for="video">Browse video</label><input id="video" name="video" type="file" accept="video/*" required><div class="filename" id="filename">No video selected</div></div>
<div class="modes"><label class="mode"><input type="radio" name="mode" value="gfpgan" checked><span><b>GFPGAN Face Restoration</b><small>Restore faces and keep the original video resolution.</small></span></label>
<label class="mode"><input type="radio" name="mode" value="combined"><span><b>GFPGAN + Real-ESRGAN 2×</b><small>Restore faces and double the full video resolution.</small></span></label></div><button class="start" id="start">START RESTORATION</button></form>
<p class="hint">The source video is never modified. Original audio is copied into the finished video.</p></section>
<section class="panel"><div class="status"><div><h2>2. Live activity</h2><p class="sub" style="margin:4px 0 0">Processing status and estimated time</p></div><span class="pill" id="pill">READY</span></div>
<div class="statusline" id="status">Waiting for a video…</div><div class="bar"><div class="fill" id="fill"></div></div>
<div class="stats"><div class="stat"><span>PROGRESS</span><b id="progress">0%</b></div><div class="stat"><span>ELAPSED</span><b id="elapsed">00:00</b></div><div class="stat"><span>ETA</span><b id="eta">—</b></div></div>
<div class="stats"><div class="stat"><span>FRAMES</span><b id="frames">0 / 0</b></div><div class="stat"><span>SPEED</span><b id="fps">—</b></div><div class="stat"><span>DEVICE</span><b>{{ device }}</b></div></div>
<div class="error" id="error"></div><div class="result" id="result"><b>✓ Your video is ready</b><p id="resultname" style="margin:6px 0 12px;color:#b7c9d0;font-size:12px"></p><video id="preview" controls playsinline preload="metadata"></video></div>
<button class="cancel" id="cancel">CANCEL JOB</button></section></div></main>
<script>
const el=id=>document.getElementById(id);
function fmt(s){if(s===null||!Number.isFinite(Number(s)))return "—";s=Math.max(0,Math.floor(Number(s)));let h=Math.floor(s/3600),m=Math.floor(s%3600/60),v=s%60;return h?String(h).padStart(2,"0")+":"+String(m).padStart(2,"0")+":"+String(v).padStart(2,"0"):String(m).padStart(2,"0")+":"+String(v).padStart(2,"0")}
let poller=null;
el("video").addEventListener("change",()=>{el("filename").textContent=el("video").files[0]?.name||"No video selected"});
const dz=el("dropzone");
dz.addEventListener("dragover",e=>{e.preventDefault();dz.style.borderColor="var(--cyan)"});
dz.addEventListener("dragleave",()=>{dz.style.borderColor=""});
dz.addEventListener("drop",e=>{e.preventDefault();dz.style.borderColor="";if(e.dataTransfer.files.length){el("video").files=e.dataTransfer.files;el("video").dispatchEvent(new Event("change"))}});
el("form").addEventListener("submit",async e=>{e.preventDefault();if(!el("video").files.length)return;el("start").disabled=true;el("error").textContent="";el("result").style.display="none";el("cancel").style.display="block";el("pill").textContent="STARTING";try{let r=await fetch("/start",{method:"POST",body:new FormData(e.target)}),d=await r.json();if(!r.ok)throw Error(d.error||"Could not start");if(poller)clearInterval(poller);poller=setInterval(refresh,900);refresh()}catch(err){el("error").textContent=err.message;el("start").disabled=false;el("cancel").style.display="none"}});
el("cancel").onclick=async()=>{await fetch("/cancel",{method:"POST"});el("cancel").disabled=true;el("status").textContent="Cancelling after current frame…"};
async function refresh(){try{let j=await (await fetch("/status")).json();el("status").textContent=j.status;el("pill").textContent=j.running?"RUNNING":(j.error?"ERROR":(j.output?"DONE":"READY"));el("fill").style.width=(j.progress||0)+"%";el("progress").textContent=(j.progress||0)+"%";el("elapsed").textContent=fmt(j.elapsed);el("eta").textContent=j.eta==null?"—":fmt(j.eta);el("frames").textContent=(j.current||0)+" / "+(j.total||0);el("fps").textContent=j.fps?j.fps+" fps":"—";el("error").textContent=j.error||"";if(j.output){el("result").style.display="block";el("resultname").textContent=j.output;if(el("preview").dataset.filename!==j.output){el("preview").dataset.filename=j.output;el("preview").src="/play/"+encodeURIComponent(j.output);el("preview").load()}}if(!j.running){el("start").disabled=false;el("cancel").style.display="none";el("cancel").disabled=false;if(poller){clearInterval(poller);poller=null}}}catch(e){}}
</script></body></html>"""

@app.get("/")
def home():
    device=("CUDA · "+torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU"
    return render_template_string(PAGE,device=device)

@app.post("/start")
def start():
    global START
    if status_copy()["running"]: return jsonify(error="A restoration is already running."),409
    f=request.files.get("video")
    if not f or not f.filename: return jsonify(error="Choose a video first."),400
    name=secure_filename(f.filename); ext=Path(name).suffix.lower()
    if ext not in EXTS: return jsonify(error="Unsupported video format."),400
    mode=request.form.get("mode","gfpgan")
    if mode not in ("gfpgan","combined"): return jsonify(error="Invalid mode."),400
    jid=uuid.uuid4().hex
    source=UPLOADS/(Path(name).stem+"_"+jid[:8]+ext); f.save(source)
    START=0.0
    state(running=True,status="Queued…",progress=0,current=0,total=0,elapsed=0,eta=None,fps=0,output=None,error=None,cancel=False)
    threading.Thread(target=worker,args=(source,mode),daemon=True).start()
    return jsonify(ok=True)

@app.get("/status")
def get_status(): return jsonify(status_copy())

@app.post("/cancel")
def cancel():
    with LOCK:
        if JOB["running"]: JOB["cancel"]=True
    return jsonify(ok=True)

@app.get("/play/<path:filename>")
def play_file(filename):
    path=(OUTPUTS/secure_filename(filename)).resolve()
    if path.parent!=OUTPUTS.resolve() or not path.is_file(): return "File not found",404
    # conditional=True enables HTTP byte-range requests for seeking in the browser player.
    return send_file(path,mimetype="video/mp4",as_attachment=False,download_name=path.name,conditional=True,max_age=0)

if __name__=="__main__":
    print("Video Restore Studio: http://127.0.0.1:7861")
    print("Device: "+DEVICE+((" — "+torch.cuda.get_device_name(0)) if DEVICE=="cuda" else ""))
    app.run(host="127.0.0.1",port=7861,debug=False,threaded=True,use_reloader=False)
