from __future__ import annotations

import io
import math
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for

from management.settings import SETTINGS

DEFAULT_TURBO_LORA = Path(r"C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\loras\\minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
from runtime.device_probe import collect_device_status
from runtime.jobs import GenerationJobManager


def _pipeline_factory():
    from engine.pipeline import H3Pipeline
    return H3Pipeline(
        model_path=SETTINGS.model_path,
        qwen_path=SETTINGS.qwen_model_path,
        clip_projection_path=SETTINGS.clip_projection_path,
        video_vae_path=SETTINGS.video_vae_path,
        audio_vae_path=SETTINGS.audio_vae_path,
        output_dir=SETTINGS.output_dir,
        qwen_gpu_layers=SETTINGS.qwen_gpu_layers,
    )


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = SETTINGS.secret_key
    jobs = GenerationJobManager(_pipeline_factory)
    app.extensions["h3_jobs"] = jobs

    @app.get("/")
    def index():
        return render_template(
            "beta_index.html",
            app_name="LowVRAM MiniMax H3 · LoRA Beta",
            model_path=str(SETTINGS.model_path),
        )


    @app.get("/api/system")
    def api_system():
        try:
            import psutil
            vm = psutil.virtual_memory()
            rss = psutil.Process().memory_info().rss
            mib, gib = 1024 * 1024, 1024 * 1024 * 1024
            gpu = {"available": False}
            try:
                import torch
                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info(0)
                    gpu = {"available": True, "used_gb": round((total-free)/gib, 2),
                           "total_gb": round(total/gib, 2)}
            except Exception:
                pass
            return jsonify({
                "gpu": gpu,
                "ram": {"used_gb": round(vm.used/gib, 2), "total_gb": round(vm.total/gib, 2)},
                "process": {"rss_gb": round(rss/gib, 2), "rss_mib": round(rss/mib)},
                "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
            })
        except Exception as exc:
            return jsonify({"error": type(exc).__name__ + ": " + str(exc)}), 500

    @app.get("/api/status")
    def api_status():
        status = collect_device_status(
            SETTINGS.model_path,
            SETTINGS.qwen_model_path,
            SETTINGS.clip_projection_path,
            SETTINGS.video_vae_path,
            SETTINGS.audio_vae_path,
        )
        torch_ok = bool(status["torch"].get("cuda_available"))
        llama_ok = bool(status["llama_cpp"].get("layer_output_available"))
        files_ok = all(
            status[name].get("exists")
            for name in ("model", "qwen", "clip_projection", "video_vae", "audio_vae")
        )
        ffmpeg_ok = bool(status["ffmpeg"].get("available"))
        video_vae_ok = bool(status["video_vae"].get("compatible"))
        status["inference_ready"] = torch_ok and llama_ok and files_ok and ffmpeg_ok and video_vae_ok
        status["inference_note"] = (
            "Runtime prerequisites detected. A model checkpoint preflight runs when generation starts."
            if status["inference_ready"] else
            status["video_vae"].get("reason") or
            "Check the configured Q3_K transformer, Qwen GGUF, ClipProj, both VAE checkpoints, "
            "CUDA-enabled PyTorch, the custom llama.cpp layer-output binding, and FFmpeg."
        )
        status["job"] = jobs.status()
        return jsonify(status)

    @app.post("/api/generate")
    def api_generate():
        data = request.form if request.mimetype == "multipart/form-data" else (request.get_json(silent=True) or {})
        image_path = None
        try:
            prompt = str(data.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("Enter a prompt before generating.")
            width = int(data.get("width", 608))
            height = int(data.get("height", 352))
            frames = int(data.get("frames", 22))
            fps = float(data.get("fps", 24.0))
            steps = int(data.get("steps", 4))
            seed = int(data.get("seed", 42))
            video_shift = float(data.get("video_shift", 12.0))
            audio_shift = float(data.get("audio_shift", 3.0))
            sampler = str(data.get("sampler", "res_multistep"))
            lora_path = str(data.get("lora_path", str(DEFAULT_TURBO_LORA))).strip()
            lora_strength = float(data.get("lora_strength", 1.0))
            mystic_lora_path = str(data.get("mystic_lora_path", "")).strip()
            mystic_lora_strength = float(data.get("mystic_lora_strength", 0.9))
            trim_value = data.get("trim_working_set", True)
            trim_working_set = (trim_value.strip().lower() in {"1", "true", "yes", "on"}) if isinstance(trim_value, str) else bool(trim_value)
            trim_interval_blocks = int(data.get("trim_interval_blocks", 10))
            if width <= 0 or height <= 0 or width % 32 or height % 32:
                raise ValueError("Width and height must be positive multiples of 32.")
            if frames < 5 or (frames - 5) % 17:
                raise ValueError("Frames must be 5 + 17*n (5, 22, 39, 56, ...).")
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("FPS must be positive.")
            if steps < 1:
                raise ValueError("Steps must be at least 1.")
            if not math.isfinite(lora_strength) or lora_strength < 0:
                raise ValueError("Turbo LoRA strength must be finite and nonnegative.")
            if not math.isfinite(mystic_lora_strength) or mystic_lora_strength < 0:
                raise ValueError("Mystic-V5 strength must be finite and nonnegative.")
            if not lora_path:
                raise ValueError("Turbo LoRA path is required for this beta app.")
            if not math.isfinite(video_shift) or not math.isfinite(audio_shift) or min(video_shift, audio_shift) <= 0:
                raise ValueError("Video and audio shifts must be positive.")
            if not 1 <= trim_interval_blocks <= 50:
                raise ValueError("RAM trim interval must be between 1 and 50 transformer blocks.")
            if sampler not in {"euler", "res_multistep"}:
                raise ValueError("Unsupported sampler.")
            status = collect_device_status(
                SETTINGS.model_path, SETTINGS.qwen_model_path,
                SETTINGS.clip_projection_path, SETTINGS.video_vae_path,
                SETTINGS.audio_vae_path,
            )
            ready = (
                status["torch"].get("cuda_available")
                and status["llama_cpp"].get("layer_output_available")
                and all(status[name].get("exists") for name in (
                    "model", "qwen", "clip_projection", "video_vae", "audio_vae"
                ))
                and status["ffmpeg"].get("available")
                and status["video_vae"].get("compatible")
            )
            if not ready:
                return jsonify({"error": "Runtime prerequisites are incomplete. Check System status."}), 409
            image_upload = request.files.get("image") if request.mimetype == "multipart/form-data" else None
            if image_upload and image_upload.filename:
                payload = image_upload.stream.read(20 * 1024 * 1024 + 1)
                if len(payload) > 20 * 1024 * 1024:
                    raise ValueError("Reference image must be 20 MB or smaller.")
                try:
                    from PIL import Image
                    with Image.open(io.BytesIO(payload)) as check:
                        if check.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
                            raise ValueError("Use a PNG, JPEG, WEBP, or BMP reference image.")
                        check.verify()
                except ValueError:
                    raise
                except Exception as exc:
                    raise ValueError("The uploaded reference image is invalid or unsupported.") from exc
                with tempfile.NamedTemporaryFile(prefix="h3_i2v_", suffix=".img", delete=False) as temp:
                    temp.write(payload)
                    image_path = temp.name
            job = jobs.start({
                "prompt": prompt, "width": width, "height": height,
                "frames": frames, "fps": fps, "steps": steps, "seed": seed,
                "video_shift": video_shift, "audio_shift": audio_shift,
                "sampler": sampler, "trim_working_set": trim_working_set,
                "trim_interval_blocks": trim_interval_blocks, "image_path": image_path,
                "lora_path": lora_path, "lora_strength": lora_strength,
                "mystic_lora_path": mystic_lora_path or None,
                "mystic_lora_strength": mystic_lora_strength,
            })
            return jsonify(job), 202
        except (TypeError, ValueError) as exc:
            if image_path:
                Path(image_path).unlink(missing_ok=True)
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            if image_path:
                Path(image_path).unlink(missing_ok=True)
            return jsonify({"error": str(exc)}), 409

    @app.get("/api/job")
    def api_job():
        status = jobs.status()
        if status.get("result"):
            result = dict(status["result"])
            if result.get("video_path"):
                result["video_url"] = url_for("output_file", filename=Path(result["video_path"]).name)
            if result.get("audio_path"):
                result["audio_url"] = url_for("output_file", filename=Path(result["audio_path"]).name)
            status["result"] = result
        return jsonify(status)

    @app.get("/outputs/<path:filename>")
    def output_file(filename):
        return send_from_directory(SETTINGS.output_dir, filename, as_attachment=True)

    @app.post("/api/cancel")
    def api_cancel():
        if jobs.cancel():
            return jsonify({"accepted": True})
        return jsonify({"accepted": False, "error": "No active generation job."}), 409

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "app": SETTINGS.app_name})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=SETTINGS.host, port=7861, debug=SETTINGS.debug, threaded=True)
