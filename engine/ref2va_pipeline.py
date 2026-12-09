"""Standalone image-reference REF2VA generation pipeline."""
from __future__ import annotations

import gc
import math
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

import torch
from PIL import Image

from management.settings import SETTINGS
from .audio_vae import H3AudioDecoder
from .h3_comfy_lora import H3ComfyTurboLoRA
from .h3_mystic_ref2va_lora import H3MysticRef2VALoRA
from .h3_ref2va_lora_stack import H3Ref2VALoRAStack
from .h3_sparse_native.attention import smoke_test as kitchen_smoke_test
from .media import mux_video_audio
from .model import GenerationCancelled
from .ref2va_conditioning import encode_ref2va_conditioning
from .ref2va_engine import Ref2VAModel
from .ref2va_images import Ref2VAImageEncoder, prepare_reference_image
from .video_vae import H3VideoDecoder


class Ref2VAPipeline:
    """Image-only REF2VA pipeline; no FL2VA keyframe or guide-video path."""

    def __init__(self):
        self.model_path = Path(SETTINGS.ref2va_model_path).expanduser()
        self.video_vae_path = Path(SETTINGS.video_vae_path).expanduser()
        self.audio_vae_path = Path(SETTINGS.audio_vae_path).expanduser()
        self.output_dir = Path(SETTINGS.output_dir).expanduser()
        self._model: Ref2VAModel | None = None
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._active = False

    def reset_cancel(self) -> None:
        self._cancel.clear()

    def cancel(self) -> None:
        self._cancel.set()
        if self._model is not None:
            self._model.cancel()

    def close(self) -> None:
        with self._lock:
            if self._model is not None:
                if self._model.active:
                    raise RuntimeError("Cannot close REF2VA while generation is active.")
                self._model.close()
                self._model = None

    def _get_model(self) -> Ref2VAModel:
        if self._model is None:
            self._model = Ref2VAModel(self.model_path)
        return self._model

    @torch.inference_mode()
    def generate(
        self,
        *,
        prompt: str,
        reference_images: list[Image.Image],
        width: int,
        height: int,
        frames: int,
        fps: float,
        steps: int,
        seed: int,
        turbo_lora_path: str | None = None,
        turbo_lora_strength: float = 1.0,
        mystic_lora_path: str | None = None,
        mystic_lora_strength: float = 1.0,
        progress_callback: Callable[[int, int], None] | None = None,
        stage_callback: Callable[[str], None] | None = None,
    ) -> dict:
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("Enter a video-generation prompt.")
        if not reference_images or len(reference_images) > 9:
            raise ValueError("Select between 1 and 9 reference images.")
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("Output width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Frame count must be 5 + 17*n (5, 22, 39, 56, ...).")
        if steps < 1:
            raise ValueError("At least one denoising evaluation is required.")
        if not math.isfinite(float(fps)) or fps <= 0:
            raise ValueError("FPS must be a positive finite number.")
        if seed < 0:
            raise ValueError("Seed must be a non-negative integer.")

        turbo_lora_path = str(turbo_lora_path or "").strip()
        mystic_lora_path = str(mystic_lora_path or "").strip()
        if not math.isfinite(float(turbo_lora_strength)) or float(turbo_lora_strength) < 0:
            raise ValueError("Turbo LoRA strength must be finite and nonnegative.")
        if not math.isfinite(float(mystic_lora_strength)) or float(mystic_lora_strength) < 0:
            raise ValueError("Mystic LoRA strength must be finite and nonnegative.")

        turbo_lora = (
            H3ComfyTurboLoRA(turbo_lora_path, strength=turbo_lora_strength)
            if turbo_lora_path else None
        )
        mystic_lora = (
            H3MysticRef2VALoRA(mystic_lora_path, strength=mystic_lora_strength)
            if mystic_lora_path else None
        )
        lora = H3Ref2VALoRAStack(turbo_lora, mystic_lora) if (turbo_lora or mystic_lora) else None
        if lora is not None:
            print(
                f"[REF2VA] Combined adapters validated: "
                f"Turbo={turbo_lora.summary() if turbo_lora else 'disabled'}; "
                f"Mystic={mystic_lora.summary() if mystic_lora else 'disabled'}",
                flush=True,
            )
        else:
            print("[REF2VA] Both LoRAs disabled; running without adapters.", flush=True)

        with self._lock:
            if self._active:
                raise RuntimeError("REF2VA generation is already running.")
            self._active = True
            self._cancel.clear()

        prepared_images: list[Image.Image] = []
        reference_image_info: list[dict] = []
        reference_latents = []
        model = None
        video_path = None
        audio_path = None
        try:
            if stage_callback:
                stage_callback("Preparing reference images")
            for index, image in enumerate(reference_images, start=1):
                if self._cancel.is_set():
                    raise GenerationCancelled("Cancelled while preparing reference images.")
                if stage_callback:
                    stage_callback(f"Preparing reference image {index}/{len(reference_images)}")
                prepared, prep_info = prepare_reference_image(
                    image, output_width=width, output_height=height
                )
                prepared_images.append(prepared)
                reference_image_info.append(prep_info)
                print(
                    f"[REF2VA] Reference {index}/{len(reference_images)} "
                    f"{prep_info['source_width']}x{prep_info['source_height']} -> "
                    f"{prep_info['width']}x{prep_info['height']} "
                    f"(ratio {prep_info['source_aspect_ratio']:.4f} -> "
                    f"{prep_info['prepared_aspect_ratio']:.4f}; no crop).",
                    flush=True,
                )

            if stage_callback:
                stage_callback("Loading Kitchen INT8 sparse backend")
            backend = kitchen_smoke_test()
            if not backend.get("passed"):
                raise RuntimeError("Kitchen INT8 sparse attention preflight failed.")

            if stage_callback:
                stage_callback("Encoding reference images with H3 VAE")
            image_encoder = Ref2VAImageEncoder(self.video_vae_path)
            try:
                for index, prepared in enumerate(prepared_images, start=1):
                    if self._cancel.is_set():
                        raise GenerationCancelled("Cancelled during reference VAE encoding.")
                    if stage_callback:
                        stage_callback(f"Encoding reference image {index}/{len(prepared_images)} with H3 VAE")
                    latent, info = image_encoder.encode_prepared(prepared)
                    reference_latents.append(latent)
                    print(
                        f"[REF2VA] Reference {index}/{len(prepared_images)} encoded "
                        f"{info['width']}x{info['height']} -> {info['packed_video_rows']} rows.",
                        flush=True,
                    )
            finally:
                image_encoder.close()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if self._cancel.is_set():
                raise GenerationCancelled("Cancelled after reference-image encoding.")
            if stage_callback:
                stage_callback("Encoding Qwen3-VL multimodal prompt · CUDA offload 25 layers")
            text_states, text_token_tags, qwen_report = encode_ref2va_conditioning(
                prompt, prepared_images
            )
            if self._cancel.is_set():
                raise GenerationCancelled("Cancelled after Qwen3-VL conditioning.")

            if stage_callback:
                stage_callback("Loading dedicated REF2VA checkpoint")
            model = self._get_model()

            def on_progress(done: int, total: int) -> None:
                if self._cancel.is_set():
                    raise GenerationCancelled("REF2VA cancelled at a transformer-block boundary.")
                if progress_callback:
                    progress_callback(done, total)

            if stage_callback:
                stage_callback("Running REF2VA joint audio/video denoising")
            sampled = model.generate(
                text_states=text_states,
                text_token_tags=text_token_tags,
                reference_latents=reference_latents,
                width=width,
                height=height,
                frames=frames,
                fps=fps,
                steps=steps,
                seed=seed,
                lora=lora,
                sampler="euler",
                trim_working_set=True,
                trim_interval_blocks=10,
                keep_hidden_on_cuda=False,
                sparse_video_budget=0.30,
                progress_callback=on_progress,
            )
            # Release the mmap-backed transformer before loading either decoder.
            model.close()
            self._model = None
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if self._cancel.is_set():
                raise GenerationCancelled("Cancelled after REF2VA sampling.")

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            base = self.output_dir / f"ref2va_{stamp}_{seed}"
            video_path = base.with_suffix(".mp4")
            audio_path = base.with_suffix(".wav")

            if stage_callback:
                stage_callback("Decoding generated video")
            video_decoder = H3VideoDecoder(self.video_vae_path)
            try:
                video_frames = video_decoder.decode(sampled["video_latent"])
                video_cuda_memory = video_decoder.last_cuda_memory
                video_host_memory = video_decoder.last_host_memory
            finally:
                video_decoder.close()
            del sampled["video_latent"]
            if self._cancel.is_set():
                raise GenerationCancelled("Cancelled after video decoding.")

            if stage_callback:
                stage_callback("Decoding generated audio")
            audio_decoder = H3AudioDecoder(self.audio_vae_path)
            try:
                waveform = audio_decoder.decode(sampled["audio_latent"])
                audio_host_memory = audio_decoder.last_host_memory
                audio_decoder.save_wav(waveform, audio_path)
            finally:
                audio_decoder.close()
            del sampled["audio_latent"], waveform
            if self._cancel.is_set():
                raise GenerationCancelled("Cancelled after audio decoding.")

            if stage_callback:
                stage_callback("Muxing generated audio and video")
            mux_video_audio(video_frames, audio_path, fps, video_path)
            del video_frames
            if self._cancel.is_set():
                raise GenerationCancelled("Cancelled after media assembly.")

            return {
                "video_path": str(video_path),
                "audio_path": str(audio_path),
                "elapsed_seconds": sampled["elapsed_seconds"],
                "wall_seconds": None,
                "width": width,
                "height": height,
                "frames": frames,
                "fps": fps,
                "steps": steps,
                "seed": seed,
                "lora": lora.summary() if lora is not None else {"status": "disabled"},
                "reference_count": len(prepared_images),
                "reference_images": reference_image_info,
                "reference_latent_shapes": [list(item.shape) for item in reference_latents],
                "qwen": qwen_report,
                "attention_backend": sampled["attention_backend"],
                "video_attention_budget": sampled["video_attention_budget"],
                "backend_preflight": backend,
                "video_latent_shape": sampled["video_latent_shape"],
                "audio_latent_shape": sampled["audio_latent_shape"],
                "stream_memory": sampled["stream_memory"],
                "memory": {
                    "sampler_cuda": sampled["cuda_memory"],
                    "sampler_host": sampled["host_memory"],
                    "video_vae_cuda": video_cuda_memory,
                    "video_vae_host": video_host_memory,
                    "audio_vae_host": audio_host_memory,
                },
            }
        except Exception:
            if video_path is not None:
                video_path.unlink(missing_ok=True)
            if audio_path is not None:
                audio_path.unlink(missing_ok=True)
            raise
        finally:
            if model is not None:
                try:
                    model.close()
                except Exception:
                    pass
            self._model = None
            del prepared_images, reference_image_info, reference_latents
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with self._lock:
                self._active = False
