"""Isolated FL2VA first-frame conditioning diagnostic.

Run with: python debug_flv_app.py
This file does not modify debug_app.py or the production Flask app.
It runs the real standalone generation path and records checks at each
first-frame conditioning boundary. No latent/tensor files are written.
"""
from __future__ import annotations

import gc
import json
import math
import tempfile
import threading
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template_string, request, send_from_directory

from management.settings import SETTINGS

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
_lock = threading.Lock()
_state_lock = threading.Lock()
_report: dict = {"status": "idle"}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiniMax H3 · First-frame conditioning test</title>
<style>
body{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:28px auto;padding:0 18px;max-width:900px}
.panel{background:#192331;border:1px solid #344255;border-radius:12px;padding:20px;margin:16px 0}
label{display:inline-block;margin:8px 14px 8px 0}input{margin:5px;padding:7px;background:#10151d;color:#e8edf5;border:1px solid #53647a;border-radius:6px}
button{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:11px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}
video{width:100%;max-height:480px;background:#000}.muted{color:#9aabc0}
</style></head><body>
<h1>MiniMax H3 · First-frame latent conditioning</h1>
<p class="muted">Separate diagnostic app. Does not edit or import debug_app.py.</p>
<div class="panel"><h2>Run real I2V generation</h2>
<form id="run">
<label>Reference image <input type="file" name="image" accept="image/png,image/jpeg,image/webp" required></label><br>
<label>Prompt <input name="prompt" value="A cinematic scene, natural motion" size="48" required></label><br>
<label>Width <input name="width" type="number" value="256" min="32" step="32"></label>
<label>Height <input name="height" type="number" value="256" min="32" step="32"></label>
<label>Frames <input name="frames" type="number" value="5" min="5" step="17"></label>
<label>FPS <input name="fps" type="number" value="24" min="1" step="1"></label><br>
<label>Steps <input name="steps" type="number" value="1" min="1"></label>
<label>Seed <input name="seed" type="number" value="42"></label>
<button id="submit" type="submit">Run first-frame conditioning test</button>
</form><p id="status" class="muted">Waiting for input.</p></div>
<div class="panel"><h2>Conditioning checks</h2><pre id="report">No test run yet.</pre></div>
<div class="panel"><h2>Generated result</h2><video id="video" controls playsinline hidden></video></div>
<script>
const form=document.getElementById('run'),status=document.getElementById('status');
const report=document.getElementById('report'),video=document.getElementById('video');
form.addEventListener('submit',async e=>{
 e.preventDefault();const b=document.getElementById('submit');b.disabled=true;
 status.textContent='Running full FL2VA generation. Watch the Python console for block progress.';
 report.textContent='Running…';video.hidden=true;
 try{
  const r=await fetch('/api/run',{method:'POST',body:new FormData(form)});
  const d=await r.json();if(!r.ok)throw Error(d.error||'Test failed');
  report.textContent=JSON.stringify(d.diagnostics,null,2);
  status.textContent='Generation completed. Review the conditioning checks below.';
  video.src=d.video_url+'?t='+Date.now();video.hidden=false;video.load();
 }catch(err){status.textContent='FAILED';report.textContent=err.message;}
 finally{b.disabled=false;}
});
</script></body></html>"""


def _set_report(value: dict) -> None:
    global _report
    with _state_lock:
        _report = value


def _diagnostic_classes():
    """Install temporary, process-local observers around the real pipeline."""
    import engine.pipeline as pipeline_module
    import engine.model as model_module
    from engine.h3_engine import (
        H3InferenceEngine as BaseEngine,
        VISUAL_COND_TIMESTEP,
        patchify_video,
    )
    from engine.h3_adaln import VIDEO

    OriginalEncoder = pipeline_module.H3ImageConditionEncoder

    class CapturingImageEncoder:
        def __init__(self, *args, **kwargs):
            self.inner = OriginalEncoder(*args, **kwargs)

        def encode(self, *args, **kwargs):
            latent = self.inner.encode(*args, **kwargs)
            _report["image_latent"] = {
                "shape": list(latent.shape),
                "dtype": str(latent.dtype),
                "finite": bool(torch.isfinite(latent).all().item()),
                "min": round(float(latent.min().item()), 6),
                "max": round(float(latent.max().item()), 6),
                "mean": round(float(latent.mean().item()), 6),
                "std": round(float(latent.std().item()), 6),
                "expected_shape": [1, 24, 1, int(args[2]) // 16, int(args[1]) // 16]
                    if len(args) >= 3 else "validated by H3ImageConditionEncoder",
            }
            return latent

        def close(self):
            self.inner.close()

    class InspectingEngine(BaseEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            keyframes = kwargs.get("keyframes")
            if keyframes is None and len(args) >= 3:
                keyframes = args[2]
            if not keyframes:
                _report["transformer_conditioning"] = {"status": "no keyframe received"}
                return

            latent = keyframes[0]["latent"].float().cpu()
            rows = patchify_video(latent)
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            noise = torch.randn(rows.shape, generator=generator, dtype=torch.float32, device="cpu")
            reference_rows = VISUAL_COND_TIMESTEP * rows + (1.0 - VISUAL_COND_TIMESTEP) * noise
            expected_embed = self.video_projection(reference_rows)
            actual_embed = self.keyframe_embeds[0]
            start, end = self.layout["keyframe_segments"][0]
            expected_rows_count = end - start
            max_error = float((actual_embed.float() - expected_embed.float()).abs().max().item())
            _report["transformer_conditioning"] = {
                "status": "PASS" if (
                    actual_embed.shape == expected_embed.shape
                    and actual_embed.shape[0] == expected_rows_count
                    and max_error <= 1e-6
                ) else "FAIL",
                "formula": "patchify(latent) * 0.999 + seeded_noise * 0.001",
                "visual_condition_timestep": VISUAL_COND_TIMESTEP,
                "seed": int(self.seed),
                "patch_rows_shape": list(rows.shape),
                "projected_keyframe_shape": list(actual_embed.shape),
                "independent_projection_max_abs_error": max_error,
                "packed_keyframe_segment": [int(start), int(end)],
                "packed_sequence_length": int(self.layout["seq_len"]),
                "position_rows_match": int(self.layout["position_ids"].shape[0]) == int(self.layout["seq_len"]),
                "segment_order": [kind for _, _, kind in self.layout["segments"]],
            }

        def _build_timestep_indices(self, sigma_video, sigma_audio):
            result = super()._build_timestep_indices(sigma_video, sigma_audio)
            if self.keyframe_embeds and "conditioning_timestep" not in _report.get("transformer_conditioning", {}):
                unique, indices, tags, _ = result
                start, end = self.layout["keyframe_segments"][0]
                cond_tags = tags[start:end]
                cond_indices = indices[start:end]
                values = unique[cond_indices]
                correct_tags = bool((cond_tags == VIDEO).all())
                correct_timestep = bool((values >= VISUAL_COND_TIMESTEP - 1e-7).all())
                _report["transformer_conditioning"].update({
                    "all_keyframe_rows_tagged_video": correct_tags,
                    "conditioning_timestep": float(values[0]) if len(values) else None,
                    "all_keyframe_rows_use_visual_condition_timestep": correct_timestep,
                })
                if not (correct_tags and correct_timestep):
                    _report["transformer_conditioning"]["status"] = "FAIL"
            return result

    pipeline_module.H3ImageConditionEncoder = CapturingImageEncoder
    model_module.H3InferenceEngine = InspectingEngine
    return pipeline_module.H3Pipeline


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/run")
def run_test():
    if not _lock.acquire(blocking=False):
        return jsonify({"error": "A diagnostic generation is already running."}), 409
    temp_path = None
    pipeline = None
    try:
        image_file = request.files.get("image")
        if image_file is None or not image_file.filename:
            return jsonify({"error": "Select a first-frame image."}), 400
        prompt = request.form.get("prompt", "").strip()
        if not prompt:
            return jsonify({"error": "Enter a prompt."}), 400
        width = int(request.form.get("width", 256))
        height = int(request.form.get("height", 256))
        frames = int(request.form.get("frames", 5))
        fps = float(request.form.get("fps", 24))
        steps = int(request.form.get("steps", 1))
        seed = int(request.form.get("seed", 42))
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            return jsonify({"error": "Width and height must be positive multiples of 32."}), 400
        if frames < 5 or (frames - 5) % 17:
            return jsonify({"error": "Frames must be 5 + 17*n (5, 22, 39, ...)."}), 400
        if not math.isfinite(fps) or fps <= 0 or steps < 1:
            return jsonify({"error": "FPS and steps must be positive."}), 400

        from PIL import Image
        with Image.open(image_file.stream) as check:
            if check.format not in {"PNG", "JPEG", "WEBP"}:
                return jsonify({"error": "Use PNG, JPEG, or WEBP."}), 400
            check.verify()
        image_file.stream.seek(0)
        suffix = Path(image_file.filename).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            suffix = ".img"
        with tempfile.NamedTemporaryFile(prefix="h3_flv_", suffix=suffix, delete=False) as tmp:
            tmp.write(image_file.stream.read())
            temp_path = Path(tmp.name)

        _set_report({"status": "running"})
        Pipeline = _diagnostic_classes()
        pipeline = Pipeline(
            model_path=SETTINGS.model_path,
            qwen_path=SETTINGS.qwen_model_path,
            clip_projection_path=SETTINGS.clip_projection_path,
            video_vae_path=SETTINGS.video_vae_path,
            audio_vae_path=SETTINGS.audio_vae_path,
            output_dir=SETTINGS.output_dir,
            qwen_gpu_layers=SETTINGS.qwen_gpu_layers,
        )
        result = pipeline.generate(
            prompt=prompt, width=width, height=height, frames=frames, fps=fps,
            steps=steps, seed=seed, sampler="res_multistep",
            image_path=temp_path,
        )
        diagnostics = dict(_report)
        diagnostics["generation"] = {
            "status": "completed",
            "video_latent_shape": result["video_latent_shape"],
            "audio_latent_shape": result["audio_latent_shape"],
            "elapsed_seconds": round(float(result["elapsed_seconds"]), 2),
        }
        if diagnostics.get("transformer_conditioning", {}).get("status") != "PASS":
            diagnostics["overall_conditioning_test"] = "FAIL — inspect conditioning diagnostics"
        else:
            diagnostics["overall_conditioning_test"] = "PASS — first-frame latent reached the FL2VA context"
        video_path = Path(result["video_path"]).resolve()
        if not video_path.is_file():
            raise RuntimeError("Generation returned, but the output video was not found.")
        return jsonify({
            "diagnostics": diagnostics,
            "video_url": f"/result/{video_path.name}",
        })
    except Exception as exc:
        _set_report({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        return jsonify({"error": f"{type(exc).__name__}: {exc}", "diagnostics": _report}), 500
    finally:
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                pass
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _lock.release()


@app.get("/result/<path:filename>")
def result_file(filename: str):
    return send_from_directory(SETTINGS.output_dir, filename, as_attachment=False)


if __name__ == "__main__":
    print("MiniMax H3 first-frame conditioning diagnostic: http://127.0.0.1:7861", flush=True)
    app.run(host="127.0.0.1", port=7861, debug=False, threaded=True)
