"""MiniMax H3 FL2VA synchronized audio/video continuation test app.

Uses native FL2VA guide conditioning: the final source clip and its matching
soundtrack are encoded to fixed video/audio guide latents. Each run samples a
73- or 56-frame window, discards the generated overlap, and appends only the
new 34-frame suffix to the original media. No latent tensors are written.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import subprocess
import threading
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template_string, request, send_from_directory

from management.settings import SETTINGS

ROOT = Path(__file__).resolve().parent
OUTPUT = SETTINGS.output_dir / "extend"
OUTPUT.mkdir(parents=True, exist_ok=True)
ALLOWED = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
FPS = 24.0
NEW_FRAMES = 34
AUDIO_RATE = 32000
AUDIO_SAMPLES_PER_TOKEN = 800
DEFAULT_TURBO_LORA = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
_lock = threading.RLock()
_active_pipeline = None
_worker = None
_cancel_requested = threading.Event()
_state = {
    "state": "idle", "stage": "Waiting", "completed": 0, "total": 0,
    "elapsed_seconds": 0.0, "eta_seconds": None, "result": None,
    "error": None, "video_url": None,
}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax H3 · AV Continuation</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#10151d;color:#e8edf5}
body{max-width:1000px;margin:30px auto;padding:0 18px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:18px;margin:15px 0}
label{display:block;margin:12px 0 5px;color:#cbd6e5}
input,textarea{box-sizing:border-box;width:100%;padding:10px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}
textarea{min-height:90px;resize:vertical;font:inherit;line-height:1.45}
button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:11px 18px;font-weight:700;cursor:pointer;margin:12px 8px 0 0}
button:disabled{opacity:.5;cursor:wait}
.track{height:12px;background:#293647;border-radius:99px;overflow:hidden;margin:12px 0}
.fill{height:100%;width:0;background:#7c9cff;transition:width .2s}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc;background:#10151d;padding:12px;border-radius:8px}
video{width:100%;max-height:520px;background:#000}
.muted{color:#9aabc0;font-size:13px;line-height:1.5}
.row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:700px){.row{grid-template-columns:1fr}}
</style></head><body>
<h1>MiniMax H3 · FL2VA video continuation</h1>
<p class="muted">Uses the final synchronized video + audio segment as native FL2VA guide latents. The generated overlap is discarded; only the new continuation is appended to your original video and soundtrack.</p>
<div class="panel">
<label>Existing generated video path</label>
<input id="path" placeholder="C:\path\to\generated_video.mp4">
<label>Continuation prompt</label>
<textarea id="prompt">Continue the action naturally from the reference clip. Preserve the same subject, appearance, clothing, environment, lighting, camera style, and voice timbre while moving the scene forward.</textarea>
<label>Turbo LoRA file</label>
<input id="lora" value="C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors">
<div class="row">
<div><label>Turbo strength</label><input id="strength" type="number" value="1.0" min="0" max="2" step="0.05"></div>
<div><label>Steps</label><input id="steps" type="number" value="4" min="1" step="1"></div>
</div>
<label>Mystic-V5 LoRA (optional — leave blank to disable)</label>
<input id="mystic" placeholder="C:\...\Mystic-V5.safetensors">
<div class="row">
<div><label>Mystic-V5 strength</label><input id="mystic_strength" type="number" value="0.9" min="0" max="2" step="0.05"></div>
<div><label>Seed</label><input id="seed" type="number" value="42" step="1"></div>
</div>
<p class="muted">Euler sampler · 24 fps · source resolution · Windows working-set trim every 10 transformer blocks. The app encodes only the final 22 frames (~0.92s, native H3 temporal grid), offloads the video VAE before encoding audio on CPU, and adds 34 frames (~1.42s) per run.</p>
<button id="run">Extend video</button><button id="cancel" disabled>Cancel</button>
</div>
<div class="panel">
<div id="stage">Waiting for a source video.</div>
<div class="track"><div id="fill" class="fill"></div></div>
<div id="timing" class="muted"></div>
<pre id="result" hidden></pre>
<video id="preview" controls hidden></video>
</div>
<script>
const $=id=>document.getElementById(id);
let poller=null;
function fmt(v){v=Math.max(0,Math.floor(v||0));return String(Math.floor(v/60)).padStart(2,"0")+":"+String(v%60).padStart(2,"0");}
async function poll(){
 try{
  const r=await fetch("/api/status"),d=await r.json();
  $("stage").textContent=d.stage||d.state;
  $("fill").style.width=(d.total?Math.min(100,100*d.completed/d.total):0)+"%";
  $("timing").textContent="Elapsed "+fmt(d.elapsed_seconds)+(d.eta_seconds!=null?" · ETA "+fmt(d.eta_seconds):"")+(d.total?" · "+d.completed+" / "+d.total+" blocks":"");
  if(d.error){$("result").hidden=false;$("result").textContent=d.error;}
  if(d.state==="completed"){
   $("result").hidden=false;$("result").textContent=JSON.stringify(d.result,null,2);
   if(d.video_url){$("preview").src=d.video_url+"?v="+Date.now();$("preview").hidden=false;}
   stopPoll();
   $("run").disabled=false;$("cancel").disabled=true;
  }else if(["error","cancelled"].includes(d.state)){
   stopPoll();$("run").disabled=false;$("cancel").disabled=true;
  }
 }catch(e){$("stage").textContent="Status polling error: "+e.message;}
}
function stopPoll(){if(poller){clearInterval(poller);poller=null;}}
$("run").onclick=async()=>{
 const payload={
  path:$("path").value.trim(),prompt:$("prompt").value.trim(),
  lora_path:$("lora").value.trim(),strength:Number($("strength").value),
  steps:Number($("steps").value),mystic_lora_path:$("mystic").value.trim(),
  mystic_strength:Number($("mystic_strength").value),seed:Number($("seed").value)
 };
 if(!payload.path||!payload.prompt||!payload.lora_path){$("stage").textContent="Enter the source video, prompt, and Turbo LoRA path.";return;}
 $("run").disabled=true;$("cancel").disabled=false;$("preview").hidden=true;$("result").hidden=true;
 try{
  const r=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const d=await r.json();if(!r.ok)throw new Error(d.error||"Could not start extension");
  $("stage").textContent="Extension queued…";stopPoll();poller=setInterval(poll,1200);poll();
 }catch(e){$("stage").textContent="Error: "+e.message;$("run").disabled=false;$("cancel").disabled=true;}
};
$("cancel").onclick=async()=>{
 $("cancel").disabled=true;
 try{await fetch("/api/cancel",{method:"POST"});$("stage").textContent="Cancellation requested…";}catch(e){}
};
</script></body></html>"""


def _run(args: list[str], *, input_bytes: bytes | None = None, timeout: int = 300) -> bytes:
    result = subprocess.run(
        args, input=input_bytes, capture_output=True, timeout=timeout, check=False
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or b"External media command failed")
        raise RuntimeError(detail.decode(errors="replace")[-1600:])
    return result.stdout


def _probe(path: Path) -> dict:
    raw = _run([
        shutil.which("ffprobe") or "ffprobe", "-v", "error",
        "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    return json.loads(raw)


def _rate(value: str | None) -> float | None:
    try:
        rate = float(Fraction(value or ""))
        return rate if math.isfinite(rate) and rate > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _count_frames(path: Path) -> int:
    raw = _run([
        shutil.which("ffprobe") or "ffprobe", "-v", "error",
        "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "json", str(path),
    ])
    info = json.loads(raw)
    return int(info["streams"][0]["nb_read_frames"])


def _read_rgb_frames(path: Path, width: int, height: int, expected: int) -> np.ndarray:
    raw = _run([
        shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-i", str(path),
        "-map", "0:v:0", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "pipe:1",
    ], timeout=300)
    frame_bytes = width * height * 3
    if len(raw) % frame_bytes:
        raise RuntimeError("Decoded RGB frame stream has an invalid byte count.")
    count = len(raw) // frame_bytes
    if count != expected:
        raise RuntimeError(f"Expected {expected} frames from {path.name}, decoded {count}.")
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, height, width, 3).copy()


def _write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(AUDIO_RATE)
        wav.writeframes(pcm)


def _read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 2 or wav.getsampwidth() != 2 or wav.getframerate() != AUDIO_RATE:
            raise ValueError(f"{path.name} must be 32 kHz stereo 16-bit PCM.")
        count = wav.getnframes()
        return wav.readframes(count), count


def _fit_pcm(pcm: bytes, current_samples: int, wanted_samples: int) -> bytes:
    wanted_bytes = wanted_samples * 2 * 2
    data = pcm[:wanted_bytes]
    if len(data) < wanted_bytes:
        data += bytes(wanted_bytes - len(data))
    return data


def _prepare_reference(source: Path) -> dict:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Both ffmpeg and ffprobe must be installed and available on PATH.")
    if not source.is_file():
        raise FileNotFoundError(f"Source video does not exist: {source}")
    if source.suffix.lower() not in ALLOWED:
        raise ValueError(f"Unsupported video extension: {source.suffix}")

    info = _probe(source)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None or audio is None:
        raise ValueError("The source must contain both video and audio; synchronized voice continuity is required.")
    width, height = int(video["width"]), int(video["height"])
    if width % 32 or height % 32:
        raise ValueError(f"Source dimensions {width}x{height} must both be multiples of 32.")
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
    if fps is None or abs(fps - FPS) > 0.02:
        raise ValueError(f"Source must be 24 fps for exact H3 AV alignment; detected {fps}.")
    source_frames = _count_frames(source)
    if source_frames < 22:
        raise ValueError("Source must contain at least 22 frames (~0.92 seconds).")

    guide_frames = 22  # Native H3 minimum guide: 5 + 17 frames (~0.92 s).
    window_frames = guide_frames + NEW_FRAMES
    guide_seconds = guide_frames / FPS
    start = max(0.0, (source_frames - guide_frames) / FPS)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tag = f"guide_{time.time_ns()}"
    guide_video_path = OUTPUT / f"{tag}.mkv"
    guide_audio_path = OUTPUT / f"{tag}.wav"
    source_audio_path = OUTPUT / f"{tag}_source.wav"

    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    _run([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.9f}", "-i", str(source),
        "-vf", "fps=24", "-frames:v", str(guide_frames),
        "-an", "-c:v", "ffv1", "-level", "3",
        str(guide_video_path),
    ])
    _run([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.9f}", "-i", str(source), "-t", f"{guide_seconds:.9f}",
        "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(AUDIO_RATE),
        "-c:a", "pcm_s16le", str(guide_audio_path),
    ])
    _run([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(source), "-map", "0:a:0", "-vn",
        "-ac", "2", "-ar", str(AUDIO_RATE), "-c:a", "pcm_s16le",
        str(source_audio_path),
    ], timeout=600)

    guide_video_info = _probe(guide_video_path)
    guide_stream = next(s for s in guide_video_info["streams"] if s.get("codec_type") == "video")
    if int(guide_stream["width"]) != width or int(guide_stream["height"]) != height:
        raise RuntimeError("Extracted guide video dimensions changed unexpectedly.")
    frames = _read_rgb_frames(guide_video_path, width, height, guide_frames)

    guide_pcm, guide_samples = _read_wav_pcm(guide_audio_path)
    expected_guide_samples = round(guide_seconds * AUDIO_RATE)
    guide_pcm = _fit_pcm(guide_pcm, guide_samples, expected_guide_samples)
    _write_wav(guide_audio_path, guide_pcm)

    return {
        "source": source,
        "source_frames": source_frames,
        "width": width,
        "height": height,
        "guide_frames": guide_frames,
        "window_frames": window_frames,
        "appended_frames": NEW_FRAMES,
        "guide_video_frames": frames,
        "guide_audio_path": guide_audio_path,
        "source_audio_path": source_audio_path,
        "guide_video_path": guide_video_path,
    }


def _encode_suffix_video(generated_video: Path, prepared: dict, suffix_path: Path) -> None:
    width, height = prepared["width"], prepared["height"]
    window_frames = prepared["window_frames"]
    ref_frames = prepared["guide_frames"]
    generated = _read_rgb_frames(generated_video, width, height, window_frames)
    suffix = generated[ref_frames:ref_frames + NEW_FRAMES]
    if suffix.shape[0] != NEW_FRAMES:
        raise RuntimeError(f"Generated window yielded {suffix.shape[0]} new frames; expected {NEW_FRAMES}.")
    _run([
        shutil.which("ffmpeg") or "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", "24", "-i", "pipe:0", "-an", "-c:v", "ffv1", "-level", "3",
        str(suffix_path),
    ], input_bytes=suffix.tobytes(), timeout=300)
    del generated, suffix


def _assemble_final(source: Path, generated_video: Path, generated_audio: Path, prepared: dict) -> Path:
    tag = f"extended_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000:06d}"
    suffix_video = OUTPUT / f"{tag}_suffix.mkv"
    combined_audio = OUTPUT / f"{tag}_audio.wav"
    final_path = OUTPUT / f"{tag}.mp4"
    succeeded = False
    try:
        _encode_suffix_video(generated_video, prepared, suffix_video)

        source_pcm, source_samples = _read_wav_pcm(prepared["source_audio_path"])
        target_source_samples = round(prepared["source_frames"] / FPS * AUDIO_RATE)
        source_pcm = _fit_pcm(source_pcm, source_samples, target_source_samples)

        generated_pcm, generated_samples = _read_wav_pcm(generated_audio)
        guide_tokens = round(prepared["guide_frames"] / FPS * 40.0)
        guide_samples = guide_tokens * AUDIO_SAMPLES_PER_TOKEN
        suffix_samples = round(NEW_FRAMES / FPS * AUDIO_RATE)
        available_suffix_samples = generated_samples - guide_samples
        if available_suffix_samples < 1:
            raise RuntimeError("Generated audio contains no samples beyond the synchronized guide.")
        start_byte = guide_samples * 4
        take_samples = min(suffix_samples, available_suffix_samples)
        suffix_pcm = generated_pcm[start_byte:start_byte + take_samples * 4]
        # The 17n+5 video grid and 40-Hz audio grid can differ by up to one
        # audio token at a boundary. Pad only that tiny remainder to keep mux sync.
        if len(suffix_pcm) < suffix_samples * 4:
            suffix_pcm += bytes(suffix_samples * 4 - len(suffix_pcm))
        _write_wav(combined_audio, source_pcm + suffix_pcm)

        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        filter_graph = (
            "[0:v:0]fps=24,setsar=1,format=yuv420p[v0];"
            "[1:v:0]fps=24,setsar=1,format=yuv420p[v1];"
            "[v0][v1]concat=n=2:v=1:a=0[v]"
        )
        _run([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source), "-i", str(suffix_video), "-i", str(combined_audio),
            "-filter_complex", filter_graph, "-map", "[v]", "-map", "2:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(final_path),
        ], timeout=900)
        succeeded = True
        return final_path
    finally:
        suffix_video.unlink(missing_ok=True)
        combined_audio.unlink(missing_ok=True)
        if not succeeded:
            final_path.unlink(missing_ok=True)

def _set_state(**values) -> None:
    with _lock:
        _state.update(values)


def _run_job(args: dict) -> None:
    global _active_pipeline
    started = time.perf_counter()
    pipeline = None
    prepared = None
    generated_paths = []
    try:
        source = Path(args["path"]).expanduser().resolve()
        _set_state(state="running", stage="Preparing synchronized source guide", completed=0, total=0,
                   elapsed_seconds=0.0, eta_seconds=None, error=None, result=None, video_url=None)
        prepared = _prepare_reference(source)
        if _cancel_requested.is_set():
            _set_state(state="cancelled", stage="Cancelled before latent encoding")
            return
        guide_frames = prepared["guide_video_frames"]
        guide_audio_path = prepared["guide_audio_path"]

        from engine.pipeline import H3Pipeline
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
        if _cancel_requested.is_set():
            pipeline.cancel()

        _set_state(stage=f"Encoding {prepared['guide_frames']} synchronized video/audio frames")
        sampling_started = None
        def on_stage(stage: str):
            _set_state(
                stage=stage,
                elapsed_seconds=time.perf_counter() - started,
                eta_seconds=None,
            )

        def on_progress(done: int, total: int):
            nonlocal sampling_started
            now = time.perf_counter()
            if sampling_started is None:
                sampling_started = now
            elapsed = now - started
            sampling_elapsed = now - sampling_started
            eta = sampling_elapsed / done * (total - done) if done > 0 and total > done else 0.0
            _set_state(
                stage="FL2VA Turbo transformer sampling",
                completed=int(done), total=int(total),
                elapsed_seconds=elapsed, eta_seconds=eta,
            )

        result = pipeline.generate(
            prompt=args["prompt"],
            width=prepared["width"],
            height=prepared["height"],
            frames=prepared["window_frames"],
            fps=FPS,
            steps=args["steps"],
            seed=args["seed"],
            video_shift=12.0,
            audio_shift=3.0,
            sampler="euler",
            trim_working_set=True,
            trim_interval_blocks=10,
            lora_path=args["lora_path"],
            lora_strength=args["strength"],
            mystic_lora_path=args["mystic_lora_path"] or None,
            mystic_lora_strength=args["mystic_strength"],
            guide_video_frames=guide_frames,
            guide_audio_path=guide_audio_path,
            guide_frame_index=0,
            progress_callback=on_progress,
            stage_callback=on_stage,
        )
        generated_video = Path(result["video_path"]).resolve()
        generated_audio = Path(result["audio_path"]).resolve()
        generated_paths.extend((generated_video, generated_audio))
        _set_state(stage="Keeping the generated suffix and assembling the extended MP4",
                   elapsed_seconds=time.perf_counter() - started, eta_seconds=None)

        final_path = _assemble_final(source, generated_video, generated_audio, prepared)
        elapsed = time.perf_counter() - started
        _set_state(
            state="completed", stage="Extension complete",
            completed=args["steps"] * 50, total=args["steps"] * 50,
            elapsed_seconds=elapsed, eta_seconds=0.0,
            video_url=f"/output/{final_path.name}",
            result={
                "status": "completed",
                "source": str(source),
                "output": str(final_path),
                "dimensions": f"{prepared['width']}x{prepared['height']}",
                "fps": FPS,
                "reference_frames": prepared["guide_frames"],
                "reference_seconds": round(prepared["guide_frames"] / FPS, 4),
                "window_frames": prepared["window_frames"],
                "appended_frames": NEW_FRAMES,
                "appended_seconds": round(NEW_FRAMES / FPS, 4),
                "sampler": "euler",
                "steps": args["steps"],
                "seed": args["seed"],
                "adapter_strengths": {
                    "turbo": args["strength"],
                    "mystic_v5": args["mystic_strength"] if args["mystic_lora_path"] else None,
                },
                "video_guide_latent_shape": [1, 24, ((prepared["guide_frames"] - 5) // 17) * 5 + 2,
                                             prepared["height"] // 16, prepared["width"] // 16],
                "audio_guide_tokens": round(prepared["guide_frames"] / FPS * 40.0),
                "generated_video_latent_shape": result["video_latent_shape"],
                "generated_audio_latent_shape": result["audio_latent_shape"],
                "sampler_seconds": round(float(result["elapsed_seconds"]), 2),
                "wall_seconds": round(elapsed, 2),
                "memory": result["memory"],
                "lora": result.get("lora"),
            },
        )
    except Exception as exc:
        if _cancel_requested.is_set() or type(exc).__name__ == "GenerationCancelled":
            _set_state(
                state="cancelled", stage="Extension cancelled", error=None,
                elapsed_seconds=time.perf_counter() - started,
            )
        else:
            _set_state(
                state="error", stage="Extension failed",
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
        if prepared:
            for key in ("guide_video_path", "guide_audio_path", "source_audio_path"):
                try:
                    prepared[key].unlink(missing_ok=True)
                except OSError:
                    pass
        for path in generated_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/run")
def api_run():
    global _worker
    try:
        data = request.get_json(silent=True) or {}
        source = str(data.get("path", "")).strip().strip('"')
        prompt = str(data.get("prompt", "")).strip()
        if not source or not prompt:
            raise ValueError("Source video path and continuation prompt are required.")
        lora_path = Path(str(data.get("lora_path", DEFAULT_TURBO_LORA)).strip()).expanduser()
        if not lora_path.is_absolute():
            lora_path = (ROOT / lora_path).resolve()
        if not lora_path.is_file():
            raise FileNotFoundError(f"Turbo LoRA not found: {lora_path}")
        mystic_value = str(data.get("mystic_lora_path", "")).strip()
        mystic_path = Path(mystic_value).expanduser() if mystic_value else None
        if mystic_path is not None and not mystic_path.is_absolute():
            mystic_path = (ROOT / mystic_path).resolve()
        if mystic_path is not None and not mystic_path.is_file():
            raise FileNotFoundError(f"Mystic-V5 LoRA not found: {mystic_path}")
        strength = float(data.get("strength", 1.0))
        mystic_strength = float(data.get("mystic_strength", 0.9))
        steps = int(data.get("steps", 4))
        seed = int(data.get("seed", 42))
        if not math.isfinite(strength) or not 0 <= strength <= 2:
            raise ValueError("Turbo strength must be between 0 and 2.")
        if not math.isfinite(mystic_strength) or not 0 <= mystic_strength <= 2:
            raise ValueError("Mystic strength must be between 0 and 2.")
        if steps < 1:
            raise ValueError("Steps must be at least 1.")
        args = {
            "path": source, "prompt": prompt, "lora_path": str(lora_path),
            "strength": strength, "steps": steps,
            "mystic_lora_path": str(mystic_path) if mystic_path else "",
            "mystic_strength": mystic_strength, "seed": seed,
        }
        with _lock:
            if _state.get("state") in {"queued", "running", "cancelling"}:
                return jsonify({"error": "An extension job is already running."}), 409
            _cancel_requested.clear()
            _state.update({
                "state": "queued", "stage": "Queued", "completed": 0, "total": 0,
                "elapsed_seconds": 0.0, "eta_seconds": None, "result": None,
                "error": None, "video_url": None,
            })
            _worker = threading.Thread(target=_run_job, args=(args,), name="h3-av-continuation", daemon=True)
            _worker.start()
        return jsonify({"state": "queued"})
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400


@app.get("/api/status")
def api_status():
    with _lock:
        return jsonify(dict(_state))


@app.post("/api/cancel")
def api_cancel():
    with _lock:
        pipeline = _active_pipeline
        if _state.get("state") not in {"queued", "running"}:
            return jsonify({"cancelled": False})
        _cancel_requested.set()
        _state["state"] = "cancelling"
        _state["stage"] = "Cancellation requested"
    if pipeline is not None:
        pipeline.cancel()
    return jsonify({"cancelled": True})


@app.get("/output/<path:name>")
def output_file(name: str):
    return send_from_directory(OUTPUT, name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7864, debug=False, threaded=True)
