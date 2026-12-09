"""Isolated benchmark for CPU-hidden versus GPU-resident H3 transformer execution.

Run: python debug_gpu_resident_app.py
The production app and existing debug apps are not modified by this diagnostic.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

from management.settings import SETTINGS
from engine.pipeline import H3Pipeline
from engine.h3_transformer_ops import validate_triton_attention

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
_lock = threading.RLock()
_state = {
    "state": "idle",
    "stage": "Waiting",
    "completed": 0,
    "total": 0,
    "started": None,
    "elapsed_seconds": 0.0,
    "result": None,
    "error": None,
    "video_path": None,
}
_active_pipeline = None

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 Triton attention test</title>
<style>
body{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:28px auto;padding:0 18px;max-width:900px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:20px;margin:16px 0}
label{display:inline-block;margin:8px 14px 8px 0}input,select{margin:5px;padding:7px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}
button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:11px 18px;font-weight:700;cursor:pointer;margin-right:8px}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}
video{width:100%;max-height:480px;background:#000}.muted{color:#9aabc0}
.track{height:12px;background:#293647;border-radius:99px;overflow:hidden}.fill{height:100%;width:0;background:#7c9cff}
</style></head><body>
<h1>MiniMax H3 · Triton attention experiment</h1>
<p class="muted">Separate diagnostic. Baseline uses the existing PyTorch online-softmax attention. Experimental mode uses a Triton online-softmax kernel with full bidirectional context. The same streamed weights, transformer blocks and RAM trimming are retained.</p>
<div class="panel">
<h2>Test settings</h2>
<form id="run">
<label>Execution path
<select name="mode"><option value="torch">Baseline · PyTorch attention</option><option value="triton">Experiment · Triton attention</option></select></label><br>
<label>Prompt <input name="prompt" size="58" value="A cinematic shot of a quiet coastal road at sunrise" required></label><br>
<label>Width <input name="width" type="number" value="256" min="32" step="32"></label>
<label>Height <input name="height" type="number" value="256" min="32" step="32"></label>
<label>Frames <input name="frames" type="number" value="5" min="5" step="17"></label><br>
<label>Steps <input name="steps" type="number" value="1" min="1"></label>
<label>Seed <input name="seed" type="number" value="42"></label>
<label>FPS <input name="fps" type="number" value="24" min="1" step="1"></label>
<button id="start" type="submit">Run test</button><button id="cancel" type="button" disabled>Cancel</button>
</form>
<p id="status" class="muted">Waiting.</p>
<div class="track"><div id="fill" class="fill"></div></div>
<p class="muted"><span id="stage">Ready</span> · <span id="progress">0 / 0 blocks</span> · <span id="elapsed">00:00:00</span></p>
</div>
<div class="panel"><h2>Runtime / Triton attention</h2><pre id="runtime">Checking...</pre></div>
<div class="panel"><h2>Result and memory report</h2><pre id="report">No run yet.</pre></div>
<div class="panel"><h2>Generated video</h2><video id="video" controls playsinline hidden></video></div>
<script>
const form=document.getElementById('run'),start=document.getElementById('start'),cancel=document.getElementById('cancel');
const statusEl=document.getElementById('status'),report=document.getElementById('report'),video=document.getElementById('video');
const fill=document.getElementById('fill'),stage=document.getElementById('stage'),progress=document.getElementById('progress'),elapsed=document.getElementById('elapsed');
let poll=null;
const clock=s=>{s=Math.max(0,Math.floor(s||0));return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':')};
async function refresh(){
 const r=await fetch('/api/state'),s=await r.json();
 stage.textContent=s.stage||s.state;progress.textContent=(s.completed||0)+' / '+(s.total||0)+' blocks';elapsed.textContent=clock(s.elapsed_seconds);
 fill.style.width=(s.total?Math.min(100,100*s.completed/s.total):0)+'%';
 statusEl.textContent=s.state+(s.error?' · '+s.error:'');
 const active=['queued','running','cancelling'].includes(s.state);
 start.disabled=active;cancel.disabled=!active;
 if(s.result){report.textContent=JSON.stringify(s.result,null,2);video.src='/api/video?'+Date.now();video.hidden=false;}
 if(s.error)report.textContent=s.error;
 if(!active&&poll){clearInterval(poll);poll=null;}
}
form.addEventListener('submit',async e=>{e.preventDefault();report.textContent='Starting...';video.hidden=true;
 const data=Object.fromEntries(new FormData(form).entries());
 const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
 const x=await r.json();if(!r.ok){statusEl.textContent=x.error||'Could not start';return;}
 if(poll)clearInterval(poll);poll=setInterval(refresh,1000);refresh();
});
cancel.addEventListener('click',async()=>{await fetch('/api/cancel',{method:'POST'});refresh();});
fetch('/api/runtime').then(r=>r.json()).then(x=>document.getElementById('runtime').textContent=JSON.stringify(x,null,2)).catch(e=>document.getElementById('runtime').textContent=String(e));
</script></body></html>"""


def _run_job(args: dict) -> None:
    global _active_pipeline
    started = time.perf_counter()
    pipeline = H3Pipeline(
        model_path=SETTINGS.model_path,
        qwen_path=SETTINGS.qwen_model_path,
        clip_projection_path=SETTINGS.clip_projection_path,
        video_vae_path=SETTINGS.video_vae_path,
        audio_vae_path=SETTINGS.audio_vae_path,
        output_dir=SETTINGS.output_dir,
        qwen_gpu_layers=SETTINGS.qwen_gpu_layers,
    )
    with _lock:
        _active_pipeline = pipeline
        _state.update(state="running", stage="Preparing pipeline", started=started)

    def on_progress(completed: int, total: int) -> None:
        with _lock:
            _state.update(
                stage="Transformer blocks",
                completed=int(completed),
                total=int(total),
                elapsed_seconds=time.perf_counter() - started,
            )

    try:
        triton_parity = None
        if args["mode"] == "triton":
            with _lock:
                _state.update(stage="Triton parity check", completed=0, total=0)
            triton_parity = validate_triton_attention()
        result = pipeline.generate(
            prompt=args["prompt"],
            width=args["width"],
            height=args["height"],
            frames=args["frames"],
            fps=args["fps"],
            steps=args["steps"],
            seed=args["seed"],
            trim_working_set=True,
            trim_interval_blocks=10,
            keep_hidden_on_cuda=False,
            use_triton_attention=args["mode"] == "triton",
            progress_callback=on_progress,
        )
        with _lock:
            _state.update(
                state="completed",
                stage="Complete",
                result={
                    "mode": args["mode"],
                    "triton_parity": triton_parity,
                    "sampler_seconds": result["elapsed_seconds"],
                    "wall_seconds": round(time.perf_counter() - started, 2),
                    "dimensions": f'{result["width"]}x{result["height"]}',
                    "frames": result["frames"],
                    "steps": result["steps"],
                    "video_latent_shape": result["video_latent_shape"],
                    "audio_latent_shape": result["audio_latent_shape"],
                    "memory": result["memory"],
                    "stream_memory": result["stream_memory"],
                },
                video_path=result["video_path"],
                elapsed_seconds=time.perf_counter() - started,
            )
    except Exception as exc:
        with _lock:
            _state.update(
                state="error",
                stage="Failed",
                error=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.perf_counter() - started,
            )
    finally:
        try:
            pipeline.close()
        except Exception:
            pass
        with _lock:
            _active_pipeline = None


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/runtime")
def runtime():
    info = {"python_triton": None, "cuda": False, "device": None}
    try:
        import triton
        info["python_triton"] = getattr(triton, "__version__", "installed")
        info["triton_role"] = "Triton attention kernel available for the experimental mode; baseline remains PyTorch."
    except Exception as exc:
        info["triton_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["device"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            info["cuda_free_gb"] = round(free / (1024 ** 3), 2)
            info["cuda_total_gb"] = round(total / (1024 ** 3), 2)
    except Exception as exc:
        info["torch_error"] = f"{type(exc).__name__}: {exc}"
    return jsonify(info)


@app.post("/api/run")
def run():
    data = request.get_json(silent=True) or {}
    try:
        args = {
            "mode": str(data.get("mode", "torch")),
            "prompt": str(data.get("prompt", "")).strip(),
            "width": int(data.get("width", 256)),
            "height": int(data.get("height", 256)),
            "frames": int(data.get("frames", 5)),
            "steps": int(data.get("steps", 1)),
            "seed": int(data.get("seed", 42)),
            "fps": float(data.get("fps", 24)),
        }
        if args["mode"] not in {"torch", "triton"}:
            raise ValueError("Unknown execution mode.")
        if not args["prompt"]:
            raise ValueError("Enter a prompt.")
        if args["width"] < 32 or args["height"] < 32 or args["width"] % 32 or args["height"] % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if args["frames"] < 5 or (args["frames"] - 5) % 17:
            raise ValueError("Frames must be 5 + 17*n (5, 22, 39, ...).")
        if args["steps"] < 1 or args["fps"] <= 0:
            raise ValueError("Steps and FPS must be positive.")
        with _lock:
            if _state["state"] in {"queued", "running", "cancelling"}:
                raise RuntimeError("A test is already running.")
            _state.update(
                state="queued", stage="Queued", completed=0, total=0,
                started=None, elapsed_seconds=0.0, result=None,
                error=None, video_path=None,
            )
        thread = threading.Thread(target=_run_job, args=(args,), daemon=True, name="h3-triton-attention-test")
        thread.start()
        return jsonify({"state": "queued"})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400


@app.get("/api/state")
def state():
    with _lock:
        result = dict(_state)
        result.pop("started", None)
        result.pop("video_path", None)
        if result["state"] in {"running", "cancelling"} and _state["started"] is not None:
            result["elapsed_seconds"] = time.perf_counter() - _state["started"]
    return jsonify(result)


@app.post("/api/cancel")
def cancel():
    with _lock:
        pipeline = _active_pipeline
        if pipeline is None:
            return jsonify({"cancelled": False})
        _state["state"] = "cancelling"
    pipeline.cancel()
    return jsonify({"cancelled": True})


@app.get("/api/video")
def video():
    with _lock:
        path = _state.get("video_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No completed video is available."}), 404
    return send_file(path, mimetype="video/mp4", as_attachment=False)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7862, threaded=True)
