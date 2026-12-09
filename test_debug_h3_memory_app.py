"""Isolated MiniMax H3 exact MLP activation-chunking test.

Run: python test_debug_h3_memory_app.py
Baseline keeps the original full-sequence MLP. Chunked mode runs the same
FC1/SwiGLU/FC2/residual math in token-row chunks; it does not skip blocks,
prune attention, cache residuals, or change the sampler.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

from management.settings import SETTINGS
from engine.pipeline import H3Pipeline

app = Flask(__name__)
_lock = threading.RLock()
_state = {
    "state": "idle", "stage": "Waiting", "completed": 0, "total": 0,
    "started": None, "elapsed_seconds": 0.0, "result": None,
    "error": None, "video_path": None, "audio_path": None,
}
_active_pipeline = None

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax H3 · MLP memory test</title>
<style>
body{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:26px auto;padding:0 18px;max-width:980px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:18px;margin:14px 0}
label{display:inline-block;margin:7px 12px 7px 0}input,select,textarea{margin:5px;padding:8px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}
textarea{width:min(95%,680px);height:58px}button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:11px 18px;font-weight:700;cursor:pointer;margin-right:8px}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}
video{width:100%;max-height:440px;background:#000}audio{width:100%}.muted{color:#9aabc0}.track{height:12px;background:#293647;border-radius:99px;overflow:hidden}.fill{height:100%;width:0;background:#7c9cff}
</style></head><body>
<h1>MiniMax H3 · Exact MLP memory-chunk test</h1>
<p class="muted">This is an isolated test app. Baseline uses the original full-sequence MLP. Chunked mode runs the same FC1 → SwiGLU → FC2 → gated-residual operations in smaller token batches. No attention pruning, block skipping, residual cache, or sampler changes. Expect lower peak activation VRAM; speed may be similar or slower.</p>
<div class="panel"><h2>Generation settings</h2>
<form id="run">
<label>Execution path <select name="mode"><option value="baseline">Baseline · full-sequence MLP</option><option value="chunked">Test · chunked MLP</option></select></label>
<label>MLP chunk rows <select name="chunk_rows"><option>256</option><option selected>512</option><option>1024</option><option>2048</option><option>4096</option></select></label><br>
<label>Prompt<br><textarea name="prompt" required>A cinematic close-up of a musician playing piano in a warmly lit room, natural performance and synchronized sound.</textarea></label><br>
<label>Width <input name="width" type="number" value="480" min="32" step="32"></label>
<label>Height <input name="height" type="number" value="480" min="32" step="32"></label>
<label>Frames <input name="frames" type="number" value="39" min="5" step="17"></label><br>
<label>Steps <input name="steps" type="number" value="4" min="1"></label>
<label>Seed <input name="seed" type="number" value="42"></label>
<label>FPS <input name="fps" type="number" value="24" min="1" step="1"></label>
<label>Sampler <select name="sampler"><option value="euler" selected>Euler</option><option value="res_multistep">RES multistep</option></select></label><br>
<label>Turbo LoRA path <input name="lora_path" size="58" placeholder="Optional .safetensors path"></label>
<label>Strength <input name="lora_strength" type="number" value="1" step="0.05"></label><br>
<label>Mystic LoRA path <input name="mystic_lora_path" size="58" placeholder="Optional .safetensors path"></label>
<label>Strength <input name="mystic_lora_strength" type="number" value="0.9" step="0.05"></label><br>
<button id="start" type="submit">Run test</button><button id="cancel" type="button" disabled>Cancel</button>
</form>
<p id="status" class="muted">Waiting.</p><div class="track"><div id="fill" class="fill"></div></div>
<p class="muted"><span id="stage">Ready</span> · <span id="progress">0 / 0 blocks</span> · <span id="elapsed">00:00:00</span></p>
</div>
<div class="panel"><h2>Runtime</h2><pre id="runtime">Checking...</pre></div>
<div class="panel"><h2>Result and memory report</h2><pre id="report">No run yet.</pre></div>
<div class="panel"><h2>Generated video</h2><video id="video" controls playsinline hidden></video><h3>Generated audio</h3><audio id="audio" controls hidden></audio></div>
<script>
const form=document.getElementById('run'),start=document.getElementById('start'),cancel=document.getElementById('cancel');
const statusEl=document.getElementById('status'),report=document.getElementById('report'),video=document.getElementById('video'),audio=document.getElementById('audio');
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
 if(s.result){report.textContent=JSON.stringify(s.result,null,2);video.src='/api/video?'+Date.now();video.hidden=false;audio.src='/api/audio?'+Date.now();audio.hidden=false;}
 if(s.error)report.textContent=s.error;
 if(!active&&poll){clearInterval(poll);poll=null;}
}
form.addEventListener('submit',async e=>{e.preventDefault();report.textContent='Starting...';video.hidden=true;audio.hidden=true;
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
            _state.update(stage="Transformer blocks", completed=int(completed), total=int(total),
                          elapsed_seconds=time.perf_counter() - started)

    def on_stage(value: str) -> None:
        with _lock:
            _state.update(stage=str(value), elapsed_seconds=time.perf_counter() - started)

    try:
        chunk_rows = args["chunk_rows"] if args["mode"] == "chunked" else None
        result = pipeline.generate(
            prompt=args["prompt"], width=args["width"], height=args["height"],
            frames=args["frames"], fps=args["fps"], steps=args["steps"],
            seed=args["seed"], sampler=args["sampler"],
            trim_working_set=True, trim_interval_blocks=10,
            keep_hidden_on_cuda=False, use_triton_attention=False,
            mlp_chunk_rows=chunk_rows,
            lora_path=args["lora_path"] or None,
            lora_strength=args["lora_strength"],
            mystic_lora_path=args["mystic_lora_path"] or None,
            mystic_lora_strength=args["mystic_lora_strength"],
            progress_callback=on_progress, stage_callback=on_stage,
        )
        with _lock:
            _state.update(
                state="completed", stage="Complete",
                result={
                    "mode": args["mode"], "mlp_chunk_rows": chunk_rows,
                    "sampler_seconds": result["elapsed_seconds"],
                    "wall_seconds": round(time.perf_counter() - started, 2),
                    "dimensions": f'{result["width"]}x{result["height"]}',
                    "frames": result["frames"], "steps": result["steps"],
                    "video_latent_shape": result["video_latent_shape"],
                    "audio_latent_shape": result["audio_latent_shape"],
                    "memory": result["memory"], "stream_memory": result["stream_memory"],
                    "lora": result.get("lora"),
                },
                video_path=result["video_path"], audio_path=result["audio_path"],
                elapsed_seconds=time.perf_counter() - started,
            )
    except Exception as exc:
        with _lock:
            _state.update(state="error", stage="Failed",
                          error=f"{type(exc).__name__}: {exc}",
                          elapsed_seconds=time.perf_counter() - started)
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
    import torch
    info = {
        "torch": torch.__version__, "cuda": torch.cuda.is_available(),
        "model_path": str(SETTINGS.model_path), "model_exists": SETTINGS.model_path.is_file(),
        "gpu": None, "capability": None, "cuda_free_gb": None, "cuda_total_gb": None,
    }
    if info["cuda"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["capability"] = list(torch.cuda.get_device_capability(0))
        free, total = torch.cuda.mem_get_info(0)
        info["cuda_free_gb"] = round(free / (1024 ** 3), 2)
        info["cuda_total_gb"] = round(total / (1024 ** 3), 2)
    return jsonify(info)

@app.post("/api/run")
def run():
    data = request.get_json(silent=True) or {}
    try:
        args = {
            "mode": str(data.get("mode", "baseline")),
            "chunk_rows": int(data.get("chunk_rows", 512)),
            "prompt": str(data.get("prompt", "")).strip(),
            "width": int(data.get("width", 480)), "height": int(data.get("height", 480)),
            "frames": int(data.get("frames", 39)), "steps": int(data.get("steps", 4)),
            "seed": int(data.get("seed", 42)), "fps": float(data.get("fps", 24)),
            "sampler": str(data.get("sampler", "euler")),
            "lora_path": str(data.get("lora_path", "")).strip(),
            "lora_strength": float(data.get("lora_strength", 1.0)),
            "mystic_lora_path": str(data.get("mystic_lora_path", "")).strip(),
            "mystic_lora_strength": float(data.get("mystic_lora_strength", 0.9)),
        }
        if args["mode"] not in {"baseline", "chunked"}:
            raise ValueError("Unknown execution mode.")
        if args["mode"] == "chunked" and args["chunk_rows"] not in {256, 512, 1024, 2048, 4096}:
            raise ValueError("Choose an MLP chunk size of 256, 512, 1024, 2048, or 4096.")
        if not args["prompt"]:
            raise ValueError("Enter a prompt.")
        if args["width"] < 32 or args["height"] < 32 or args["width"] % 32 or args["height"] % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if args["frames"] < 5 or (args["frames"] - 5) % 17:
            raise ValueError("Frames must be 5 + 17*n (5, 22, 39, ...).")
        if args["steps"] < 1 or args["fps"] <= 0:
            raise ValueError("Steps and FPS must be positive.")
        if args["sampler"] not in {"euler", "res_multistep"}:
            raise ValueError("Unsupported sampler.")
        if not all(map(lambda v: v == v and abs(v) != float("inf"), (args["fps"], args["lora_strength"], args["mystic_lora_strength"]))):
            raise ValueError("Numeric settings must be finite.")
        with _lock:
            if _state["state"] in {"queued", "running", "cancelling"}:
                raise RuntimeError("A test is already running.")
            _state.update(state="queued", stage="Queued", completed=0, total=0,
                          started=None, elapsed_seconds=0.0, result=None,
                          error=None, video_path=None, audio_path=None)
        threading.Thread(target=_run_job, args=(args,), daemon=True,
                         name="h3-exact-mlp-memory-test").start()
        return jsonify({"state": "queued"})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400

@app.get("/api/state")
def state():
    with _lock:
        result = dict(_state)
        result.pop("started", None); result.pop("video_path", None); result.pop("audio_path", None)
        if result["state"] in {"running", "cancelling"} and _state["started"] is not None:
            result["elapsed_seconds"] = time.perf_counter() - _state["started"]
    return jsonify(result)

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
def video():
    with _lock:
        path = _state.get("video_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated video."}), 404
    return send_file(path, mimetype="video/mp4")

@app.get("/api/audio")
def audio():
    with _lock:
        path = _state.get("audio_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated audio."}), 404
    return send_file(path, mimetype="audio/wav")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7865, debug=False, threaded=True)
