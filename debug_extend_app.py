"""MiniMax H3 video-extension media preflight.

Uses an existing local video file. Extracts the final min(2 seconds, source
duration) as one synchronized video/audio reference pair. It deliberately
does not modify the production app or write latent/debug tensor files.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_from_directory

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "extend_debug"
ALLOWED = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
app = Flask(__name__)

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 Video Extension Diagnostic</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#11151b;color:#e8edf4}
body{max-width:900px;margin:40px auto;padding:0 20px}h1{font-size:25px}
.panel{background:#1b222c;border:1px solid #303b49;border-radius:12px;padding:20px;margin:16px 0}
input{box-sizing:border-box;width:100%;padding:12px;background:#10151c;color:#fff;border:1px solid #465366;border-radius:7px}
button{margin-top:14px;padding:11px 18px;border:0;border-radius:7px;background:#4388df;color:white;font-weight:600;cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:14px;border-radius:8px}
.small{color:#a9b5c5;font-size:13px;line-height:1.5}.good{color:#75d69b}.warn{color:#f2c477}
</style></head><body>
<h1>MiniMax H3 — Video Extension Diagnostic</h1>
<div class="panel">
<p>Enter the full path to an existing generated video on this PC. The diagnostic extracts its final two seconds, or the whole clip if shorter, keeping video and audio synchronized.</p>
<label for="path">Source video path</label>
<input id="path" placeholder="C:\path\to\your\generated_video.mp4">
<button id="run">Prepare reference segment</button>
<p class="small">Requires ffmpeg and ffprobe on PATH. No production files are changed.</p>
</div>
<div class="panel"><div id="status">Waiting for a source video.</div><pre id="result" hidden></pre></div>
<script>
const $=id=>document.getElementById(id);
$("run").onclick=async()=>{
 const path=$("path").value.trim(); if(!path){$("status").textContent="Enter a video path.";return;}
 $("run").disabled=true;$("status").textContent="Inspecting source and extracting synchronized video/audio…";$("result").hidden=true;
 try{
  const r=await fetch("/api/prepare",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({path})});
  const d=await r.json();if(!r.ok)throw new Error(d.error||"Preparation failed");
  $("status").innerHTML='<span class="good">Reference media prepared.</span>';
  $("result").hidden=false;$("result").textContent=JSON.stringify(d,null,2);
 }catch(e){$("status").textContent="Error: "+e.message;}finally{$("run").disabled=false;}
};
</script></body></html>"""


def _run(args: list[str]) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=180, check=False)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "External media command failed")[-1800:])
    return result.stdout


def _probe(path: Path) -> dict:
    raw = _run([
        shutil.which("ffprobe") or "ffprobe", "-v", "error",
        "-show_streams", "-show_format", "-of", "json", str(path),
    ])
    return json.loads(raw)


def _frac(value: str | None) -> float | None:
    try:
        f = Fraction(value or "")
        return float(f) if f.denominator else None
    except (ValueError, ZeroDivisionError):
        return None


def _duration(info: dict) -> float:
    values = [info.get("format", {}).get("duration")]
    values.extend(s.get("duration") for s in info.get("streams", []))
    for value in values:
        try:
            result = float(value)
            if math.isfinite(result) and result > 0:
                return result
        except (TypeError, ValueError):
            pass
    raise ValueError("Could not determine a valid source duration.")


def _prepare(source: Path) -> dict:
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
    if video is None:
        raise ValueError("The selected file has no video stream.")
    if audio is None:
        raise ValueError(
            "The selected video has no audio stream. Audio reference latents are "
            "important for voice/timbre continuity, so this test requires source audio."
        )

    duration = _duration(info)
    ref_duration = min(2.0, duration)
    start = max(0.0, duration - ref_duration)
    fps = _frac(video.get("avg_frame_rate")) or _frac(video.get("r_frame_rate"))
    if not fps or fps <= 0:
        raise ValueError("Could not determine a valid video frame rate.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = source.stem[:64]
    video_out = OUTPUT / f"{stem}_last_reference.mkv"
    audio_out = OUTPUT / f"{stem}_last_reference_32k.wav"

    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    common = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
              "-ss", f"{start:.9f}", "-i", str(source), "-t", f"{ref_duration:.9f}"]
    _run(common + [
        "-map", "0:v:0", "-an", "-vsync", "0",
        "-c:v", "ffv1", "-level", "3", str(video_out),
    ])
    _run(common + [
        "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "32000",
        "-c:a", "pcm_s16le", str(audio_out),
    ])

    vinfo, ainfo = _probe(video_out), _probe(audio_out)
    vstream = next(s for s in vinfo["streams"] if s.get("codec_type") == "video")
    astream = next(s for s in ainfo["streams"] if s.get("codec_type") == "audio")
    extracted_duration = _duration(vinfo)
    frame_count = int(vstream.get("nb_frames") or 0)
    if frame_count <= 0:
        # Count frames explicitly; the reference segment is at most two seconds.
        counted = json.loads(_run([
            shutil.which("ffprobe") or "ffprobe", "-v", "error",
            "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json", str(video_out),
        ]))
        frame_count = int(counted["streams"][0]["nb_read_frames"])
    audio_duration = _duration(ainfo)
    audio_rate = int(astream.get("sample_rate", 0))
    if audio_rate != 32000 or int(astream.get("channels", 0)) != 2:
        raise RuntimeError("Extracted audio is not 32 kHz stereo as required.")
    if abs(extracted_duration - audio_duration) > max(0.12, 2.0 / fps):
        raise RuntimeError(
            f"Video/audio reference duration mismatch: {extracted_duration:.4f}s vs "
            f"{audio_duration:.4f}s."
        )

    # These are geometry expectations, not encoded latent tensors.
    expected_video_latent_frames = math.ceil(frame_count / 4)
    expected_audio_tokens = math.ceil(audio_duration * 40)
    return {
        "result": "MEDIA_READY_LATENTS_NOT_YET_ENCODED",
        "source": str(source),
        "source_duration_seconds": round(duration, 6),
        "source_fps": round(fps, 6),
        "reference_start_seconds": round(start, 6),
        "reference_duration_seconds": round(ref_duration, 6),
        "reference_policy": "last min(2 seconds, source duration)",
        "video": {
            "path": str(video_out),
            "frames": frame_count,
            "fps": round(_frac(vstream.get("avg_frame_rate")) or fps, 6),
            "width": int(vstream["width"]),
            "height": int(vstream["height"]),
            "expected_temporal_latent_frames_approx": expected_video_latent_frames,
            "codec": vstream.get("codec_name"),
        },
        "audio": {
            "path": str(audio_out),
            "sample_rate": audio_rate,
            "channels": int(astream["channels"]),
            "duration_seconds": round(audio_duration, 6),
            "expected_latent_tokens_40hz_approx": expected_audio_tokens,
            "codec": astream.get("codec_name"),
        },
        "alignment": {
            "duration_delta_seconds": round(abs(extracted_duration-audio_duration), 6),
            "passed": True,
        },
        "next_stage": (
            "Encode the extracted video with the H3 temporal VisualVAE and the WAV "
            "with the H3 AudioVAE encoder; then verify the joint Ref2VA reference "
            "packing. This preflight does not claim either latent encoding has run."
        ),
        "production_files_modified": False,
        "latent_files_written": False,
    }


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/prepare")
def api_prepare():
    try:
        data = request.get_json(silent=True) or {}
        raw = str(data.get("path", "")).strip().strip('"')
        if not raw:
            raise ValueError("Enter the full path to an existing video.")
        result = _prepare(Path(raw).expanduser().resolve())
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400


@app.get("/output/<path:name>")
def output_file(name: str):
    return send_from_directory(OUTPUT, name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7861, debug=False, threaded=True)
