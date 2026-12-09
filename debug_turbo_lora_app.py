"""Isolated MiniMax-H3 FL2V Turbo LoRA test app.

Run: python debug_turbo_lora_app.py
Uses the standalone pipeline and the official ComfyUI-format 4-step FL2V LoRA.
Does not modify app.py or the existing debug apps.
"""
from __future__ import annotations

import gc
import math
import threading
import time
import tempfile
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template_string, request, send_file
from PIL import Image

from management.settings import SETTINGS
from engine.pipeline import H3Pipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_LORA = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
DEFAULT_MYSTIC_LORA = Path(r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Mystic-V5.safetensors")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
_lock = threading.RLock()
_active_pipeline = None
_state = {
    "state": "idle", "stage": "Waiting", "completed": 0, "total": 0,
    "elapsed_seconds": 0.0, "eta_seconds": None, "result": None,
    "error": None, "video_path": None, "started": None,
}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax H3 · Turbo + Mystic-V5 test</title>
<style>
body{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:26px auto;padding:0 18px;max-width:960px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:18px;margin:15px 0}
label{display:inline-block;margin:7px 14px 7px 0}input,select,textarea{margin:5px;padding:7px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}textarea{display:block;box-sizing:border-box;width:min(100% - 10px,760px);min-height:104px;resize:vertical;font:inherit;line-height:1.45}
button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:11px 18px;font-weight:700;cursor:pointer;margin-right:8px}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}
video{width:100%;max-height:480px;background:#000}.muted{color:#9aabc0}
.track{height:12px;background:#293647;border-radius:99px;overflow:hidden}.fill{height:100%;width:0;background:#7c9cff}
</style></head><body>
<h1>MiniMax H3 · Turbo + Mystic-V5 FL2VA test</h1>
<p class="muted">Separate diagnostic. Streams both adapters one transformer block at a time, applies Mystic-V5 to its 50 DiT blocks and two audio projections, and keeps the existing standalone FL2VA generation path. Clear the Mystic path to run a Turbo-only baseline.</p>
<div class="panel"><h2>Generation</h2>
<form id="run">
<label>First frame (optional for T2V) <input type="file" name="image" accept="image/png,image/jpeg,image/webp"></label><br>
<label for="prompt">Prompt</label><textarea id="prompt" name="prompt" rows="4" required>A cinematic scene with natural movement</textarea><br>
<label>Turbo LoRA file <input name="lora_path" size="86" value="C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors" required></label><br>
<label>Turbo strength <input name="strength" type="number" value="0.8" min="0" max="2" step="0.05"></label><br>
<label>Mystic-V5 LoRA (optional) <input name="mystic_lora_path" size="86" value="C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\Mystic-V5.safetensors"></label><br>
<label>Mystic strength <input name="mystic_strength" type="number" value="0.9" min="0" max="2" step="0.05"></label>
<p class="muted">Leave Mystic-V5 path blank for a Turbo-only baseline. Mystic is applied to all 50 DiT blocks and its two audio projection targets; it has no token-refiner adapters.</p>
<label>Steps <input name="steps" type="number" value="4" min="1"></label>
<label>Sampler <select name="sampler"><option value="euler" selected>Euler</option><option value="res_multistep">Res multistep</option></select></label><br>
<label>Width <input name="width" type="number" value="480" min="32" step="32"></label>
<label>Height <input name="height" type="number" value="480" min="32" step="32"></label>
<label>Frames <input name="frames" type="number" value="22" min="5" step="17"></label>
<label>FPS <input name="fps" type="number" value="24" min="1"></label><br>
<label>Video shift <input name="video_shift" type="number" value="12" min="0.1" step="0.1"></label>
<label>Audio shift <input name="audio_shift" type="number" value="3" min="0.1" step="0.1"></label>
<label>Seed <input name="seed" type="number" value="42"></label><br>
<button id="start" type="submit">Run FL2VA adapter test</button><button id="cancel" type="button" disabled>Cancel</button>
</form>
<p id="status" class="muted">Waiting for input.</p>
<div class="track"><div id="fill" class="fill"></div></div>
<p class="muted"><span id="stage">Ready</span> · <span id="progress">0 / 0 blocks</span> · elapsed <span id="elapsed">00:00:00</span> · ETA <span id="eta">--:--:--</span></p>
</div>
<div class="panel"><h2>LoRA validation and generation report</h2><pre id="report">No run yet.</pre></div>
<div class="panel"><h2>Generated video</h2><video id="video" controls playsinline hidden></video></div>
<script>
const form=document.getElementById('run'),start=document.getElementById('start'),cancel=document.getElementById('cancel');
const statusEl=document.getElementById('status'),report=document.getElementById('report'),video=document.getElementById('video');
const fill=document.getElementById('fill'),stage=document.getElementById('stage'),progress=document.getElementById('progress');
const elapsed=document.getElementById('elapsed'),eta=document.getElementById('eta');
let poll=null;
const clock=s=>{if(s==null||!Number.isFinite(Number(s)))return '--:--:--';s=Math.max(0,Math.floor(s));return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(x=>String(x).padStart(2,'0')).join(':')};
async function refresh(){
 const r=await fetch('/api/state',{cache:'no-store'}),s=await r.json();
 stage.textContent=s.stage||s.state;progress.textContent=(s.completed||0)+' / '+(s.total||0)+' transformer blocks';
 elapsed.textContent=clock(s.elapsed_seconds);eta.textContent=clock(s.eta_seconds);
 fill.style.width=(s.total?Math.min(100,100*s.completed/s.total):0)+'%';
 statusEl.textContent=s.state+(s.error?' · '+s.error:'');
 const active=['queued','running','cancelling'].includes(s.state);start.disabled=active;cancel.disabled=!active;
 if(s.result){report.textContent=JSON.stringify(s.result,null,2);video.src='/api/video?'+Date.now();video.hidden=false;}
 if(s.error)report.textContent=s.error;
 if(!active&&poll){clearInterval(poll);poll=null;}
}
form.addEventListener('submit',async e=>{
 e.preventDefault();report.textContent='Starting…';video.hidden=true;
 const r=await fetch('/api/run',{method:'POST',body:new FormData(form)}),d=await r.json();
 if(!r.ok){statusEl.textContent=d.error||'Could not start';report.textContent=JSON.stringify(d,null,2);return;}
 if(poll)clearInterval(poll);poll=setInterval(refresh,750);refresh();
});
cancel.addEventListener('click',async()=>{await fetch('/api/cancel',{method:'POST'});refresh();});
</script></body></html>"""


def _set_state(**values):
    with _lock:
        _state.update(values)


def _run_job(args: dict, image_path: Path | None):
    global _active_pipeline
    started = time.perf_counter()
    pipeline = None
    try:
        _set_state(state="running", stage="Validating LoRA and loading models", started=started)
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

        def on_progress(done: int, total: int):
            elapsed_s = time.perf_counter() - started
            eta_s = (elapsed_s / done * (total - done)) if done > 0 and total > done else 0.0
            _set_state(
                stage="FL2V Turbo transformer sampling",
                completed=int(done), total=int(total),
                elapsed_seconds=elapsed_s, eta_seconds=eta_s,
            )

        result = pipeline.generate(
            prompt=args["prompt"], width=args["width"], height=args["height"],
            frames=args["frames"], fps=args["fps"], steps=args["steps"],
            seed=args["seed"], video_shift=args["video_shift"],
            audio_shift=args["audio_shift"], sampler=args["sampler"],
            trim_working_set=True, trim_interval_blocks=10,
            lora_path=args["lora_path"], lora_strength=args["strength"],
            mystic_lora_path=args["mystic_lora_path"],
            mystic_lora_strength=args["mystic_strength"],
            image_path=image_path, progress_callback=on_progress,
        )
        elapsed_s = time.perf_counter() - started
        video_path = Path(result["video_path"]).resolve()
        if not video_path.is_file():
            raise RuntimeError("Generation returned, but the MP4 output was not found.")
        _set_state(
            state="completed", stage="Complete",
            completed=args["steps"] * 50, total=args["steps"] * 50,
            elapsed_seconds=elapsed_s, eta_seconds=0.0,
            video_path=str(video_path),
            result={
                "status": "completed",
                "lora": result.get("lora"),
                "adapter_strengths": {
                    "turbo": args["strength"],
                    "mystic_v5": args["mystic_strength"] if args["mystic_lora_path"] else None,
                },
                "sampler": args["sampler"],
                "steps": result["steps"],
                "video_shift": args["video_shift"],
                "audio_shift": args["audio_shift"],
                "dimensions": f'{result["width"]}x{result["height"]}',
                "frames": result["frames"],
                "sampler_seconds": round(float(result["elapsed_seconds"]), 2),
                "wall_seconds": round(elapsed_s, 2),
                "video_latent_shape": result["video_latent_shape"],
                "audio_latent_shape": result["audio_latent_shape"],
                "memory": result["memory"],
                "stream_memory": result["stream_memory"],
            },
        )
    except Exception as exc:
        _set_state(
            state="error", stage="Failed",
            error=f"{type(exc).__name__}: {exc}",
            elapsed_seconds=time.perf_counter() - started,
        )
    finally:
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                pass
        with _lock:
            _active_pipeline = None
        if image_path is not None:
            image_path.unlink(missing_ok=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/run")
def run():
    if not _lock.acquire(blocking=False):
        return jsonify({"error": "A generation is already running."}), 409
    image_path = None
    try:
        image = request.files.get("image")
        has_image = image is not None and bool(image.filename)
        prompt = request.form.get("prompt", "").strip()
        if not prompt:
            raise ValueError("Enter a prompt.")
        lora_value = request.form.get("lora_path", "").strip()
        lora_path = Path(lora_value).expanduser() if lora_value else DEFAULT_LORA
        if not lora_path.is_absolute():
            lora_path = (ROOT / lora_path).resolve()
        if not lora_path.is_file():
            raise FileNotFoundError(f"LoRA file not found: {lora_path}")
        if has_image:
            with Image.open(image.stream) as check:
                if check.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Use PNG, JPEG, or WEBP for the first frame.")
                check.verify()
            image.stream.seek(0)
            suffix = Path(image.filename).suffix.lower()
            if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
                suffix = ".png"
            with tempfile.NamedTemporaryFile(prefix="h3_turbo_first_", suffix=suffix, delete=False) as tmp:
                tmp.write(image.stream.read())
                image_path = Path(tmp.name)

        mystic_value = request.form.get("mystic_lora_path", str(DEFAULT_MYSTIC_LORA)).strip()
        mystic_lora_path = Path(mystic_value).expanduser() if mystic_value else None
        if mystic_lora_path is not None and not mystic_lora_path.is_absolute():
            mystic_lora_path = (ROOT / mystic_lora_path).resolve()
        if mystic_lora_path is not None and not mystic_lora_path.is_file():
            raise FileNotFoundError(f"Mystic-V5 LoRA file not found: {mystic_lora_path}")

        args = {
            "prompt": prompt,
            "lora_path": str(lora_path),
            "strength": float(request.form.get("strength", 0.8)),
            "mystic_lora_path": str(mystic_lora_path) if mystic_lora_path else None,
            "mystic_strength": float(request.form.get("mystic_strength", 0.9)),
            "steps": int(request.form.get("steps", 4)),
            "sampler": request.form.get("sampler", "euler"),
            "width": int(request.form.get("width", 480)),
            "height": int(request.form.get("height", 480)),
            "frames": int(request.form.get("frames", 22)),
            "fps": float(request.form.get("fps", 24)),
            "video_shift": float(request.form.get("video_shift", 12)),
            "audio_shift": float(request.form.get("audio_shift", 3)),
            "seed": int(request.form.get("seed", 42)),
        }
        if not math.isfinite(args["strength"]) or args["strength"] < 0:
            raise ValueError("Turbo LoRA strength must be finite and nonnegative.")
        if not math.isfinite(args["mystic_strength"]) or args["mystic_strength"] < 0:
            raise ValueError("Mystic-V5 strength must be finite and nonnegative.")
        if args["steps"] < 1 or args["width"] < 32 or args["height"] < 32:
            raise ValueError("Steps and dimensions must be positive.")
        if args["width"] % 32 or args["height"] % 32:
            raise ValueError("Width and height must be multiples of 32.")
        if args["frames"] < 5 or (args["frames"] - 5) % 17:
            raise ValueError("Frames must be 5 + 17*n (5, 22, 39, 56, …).")
        if args["sampler"] not in {"euler", "res_multistep"}:
            raise ValueError("Unsupported sampler.")
        if not all(math.isfinite(args[k]) and args[k] > 0 for k in ("fps", "video_shift", "audio_shift")):
            raise ValueError("FPS and sigma shifts must be positive finite numbers.")

        _state.update(
            state="queued", stage="Queued", completed=0, total=args["steps"] * 50,
            elapsed_seconds=0.0, eta_seconds=None, result=None, error=None,
            video_path=None, started=None,
        )
        thread = threading.Thread(target=_run_job, args=(args, image_path), daemon=True, name="h3-turbo-fl2v")
        thread.start()
        image_path = None
        return jsonify({"state": "queued"})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400
    finally:
        if image_path is not None:
            image_path.unlink(missing_ok=True)
        _lock.release()


@app.get("/api/state")
def state():
    with _lock:
        result = {k: v for k, v in _state.items() if k not in {"video_path", "started"}}
        if _state["state"] in {"running", "cancelling"} and _state["started"] is not None:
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
    print("MiniMax H3 FL2VA Turbo + Mystic-V5 diagnostic: http://127.0.0.1:7863", flush=True)
    app.run(host="127.0.0.1", port=7863, debug=False, threaded=True)
