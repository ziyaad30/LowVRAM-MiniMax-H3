"""End-to-end standalone H3 text-to-video-and-audio pipeline."""
from __future__ import annotations

import threading
import gc
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .audio_vae import H3AudioDecoder
from .media import mux_video_audio
from .model import GenerationCancelled, StandaloneH3Model
from .text_encoder import encode_prompt
from .video_vae import H3ImageConditionEncoder, H3VideoDecoder
from .audio_vae_encoder import H3AudioEncoder


class H3Pipeline:
    def __init__(
        self,
        *,
        model_path: str | Path,
        qwen_path: str | Path,
        clip_projection_path: str | Path,
        video_vae_path: str | Path,
        audio_vae_path: str | Path,
        output_dir: str | Path,
        qwen_gpu_layers: int = -1,
    ):
        self.model_path = Path(model_path).expanduser()
        self.qwen_path = Path(qwen_path).expanduser()
        self.clip_projection_path = Path(clip_projection_path).expanduser()
        self.video_vae_path = Path(video_vae_path).expanduser()
        self.audio_vae_path = Path(audio_vae_path).expanduser()
        self.output_dir = Path(output_dir).expanduser()
        self.qwen_gpu_layers = int(qwen_gpu_layers)
        self._model: StandaloneH3Model | None = None
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()

    def reset_cancel(self) -> None:
        self._cancel_event.clear()

    def cancel(self) -> None:
        self._cancel_event.set()
        if self._model is not None:
            self._model.cancel()

    def close(self) -> None:
        with self._lock:
            if self._model is not None:
                if self._model.active:
                    raise RuntimeError("Cannot close the pipeline during generation.")
                self._model.close()
                self._model = None

    def _get_model(self) -> StandaloneH3Model:
        with self._lock:
            if self._model is None:
                self._model = StandaloneH3Model(self.model_path)
            return self._model

    def generate(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        frames: int,
        fps: float = 24.0,
        steps: int = 4,
        seed: int = 42,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        sampler: str = "res_multistep",
        trim_working_set: bool = True,
        trim_interval_blocks: int = 10,
        keep_hidden_on_cuda: bool = False,
        use_triton_attention: bool = False,
        mlp_chunk_rows: int | None = None,
        sparse_video_budget: float | None = None,
        sparse_video_budget_fixed: bool = False,
        profile_transformer: bool = False,
        cuda_row_tile: int = 256,
        lora_path: str | Path | None = None,
        lora_strength: float = 1.0,
        mystic_lora_path: str | Path | None = None,
        mystic_lora_strength: float = 0.9,
        image_path: str | Path | None = None,
        last_image_path: str | Path | None = None,
        guide_video_frames: np.ndarray | None = None,
        guide_audio_path: str | Path | None = None,
        guide_frame_index: int = 0,
        progress_callback: Callable[[int, int], None] | None = None,
        stage_callback: Callable[[str], None] | None = None,
    ) -> dict:
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled before prompt encoding.")
        if stage_callback is not None:
            stage_callback("Encoding prompt")
        # Qwen context is released after encoding by default; the transformer
        # remains mmap-backed and is reused between generations.
        text_states = encode_prompt(
            prompt,
            self.qwen_path,
            self.clip_projection_path,
            unload_after_encode=True,
            n_gpu_layers=self.qwen_gpu_layers,
        )
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled after prompt encoding.")
        keyframes = []
        if image_path:
            if stage_callback is not None:
                stage_callback("Encoding first-frame image")
            image_encoder = H3ImageConditionEncoder(self.video_vae_path)
            try:
                image_latent = image_encoder.encode(image_path, width, height)
                keyframes.append({"latent": image_latent, "resolved_frame_index": 0})
                print("[H3 FL2VA] First-frame conditioning is ready at frame 0.", flush=True)
            finally:
                image_encoder.close()
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled after first-frame image encoding.")

        if last_image_path:
            if stage_callback is not None:
                stage_callback("Encoding last-frame image")
            last_image_encoder = H3ImageConditionEncoder(self.video_vae_path)
            try:
                last_image_latent = last_image_encoder.encode(last_image_path, width, height)
                keyframes.append({
                    "latent": last_image_latent,
                    "resolved_frame_index": int(frames) - 1,
                })
                print(
                    f"[H3 FL2VA] Last-frame conditioning is ready at frame {int(frames) - 1}.",
                    flush=True,
                )
            finally:
                last_image_encoder.close()
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled after endpoint image encoding.")
        if (guide_video_frames is None) != (guide_audio_path is None):
            raise ValueError("Video and audio guide inputs must be supplied together.")
        if guide_video_frames is not None:
            if not isinstance(guide_video_frames, np.ndarray) or guide_video_frames.ndim != 4:
                raise ValueError("guide_video_frames must be RGB [T,H,W,3].")
            guide_count = int(guide_video_frames.shape[0])
            if guide_frame_index < 0 or guide_frame_index + guide_count > frames:
                raise ValueError("The synchronized AV guide does not fit inside the target frame range.")
            if stage_callback is not None:
                stage_callback(f"Encoding {guide_count}-frame video guide")
            print(
                f"[H3 AV Guide] Encoding {guide_count} video frames at {width}x{height}.",
                flush=True,
            )
            guide_encoder = H3ImageConditionEncoder(self.video_vae_path)
            try:
                guide_video_latent = guide_encoder.encode_video_frames(
                    guide_video_frames, width, height
                )
            finally:
                guide_encoder.close()
                # Finish releasing video-VAE CUDA allocations before constructing
                # the separate audio encoder. The guide latent is retained on CPU.
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                gc.collect()

            # Audio guide encoding is CPU-only and starts only after the video
            # encoder and its CUDA allocations have been released.
            if stage_callback is not None:
                stage_callback("Encoding synchronized audio guide")
            print("[H3 AV Guide] Encoding synchronized 32-kHz stereo audio.", flush=True)
            audio_encoder = H3AudioEncoder(self.audio_vae_path)
            try:
                expected_audio_tokens = round(guide_count / float(fps) * 40.0)
                guide_audio_latent = audio_encoder.encode_wav(
                    guide_audio_path, expected_tokens=expected_audio_tokens
                )
            finally:
                audio_encoder.close()
            target_audio_tokens = round(frames / float(fps) * 40.0)
            max_guide_audio_tokens = int(
                np.floor(target_audio_tokens - (5.0 / 3.0) * guide_frame_index * (24.0 / float(fps)))
            )
            if max_guide_audio_tokens < 1:
                raise ValueError("The AV guide starts beyond the target audio timeline.")
            if guide_audio_latent.shape[-1] > max_guide_audio_tokens:
                guide_audio_latent = guide_audio_latent[..., :max_guide_audio_tokens].contiguous()
            keyframes.append({
                "latent": guide_video_latent,
                "audio_latent": guide_audio_latent,
                "resolved_frame_index": int(guide_frame_index),
            })
            print(
                "[H3 AV Guide] Synchronized video/audio guide ready: "
                f"{tuple(guide_video_latent.shape)} + {tuple(guide_audio_latent.shape)} "
                f"at frame {guide_frame_index}.",
                flush=True,
            )
            del guide_video_latent, guide_audio_latent
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled after AV guide encoding.")

        # Load adapters only after the CPU/GPU VAE guide encoders have closed.
        # This avoids overlapping their temporary memory with the LoRA tensors.
        turbo_lora = None
        mystic_lora = None
        if lora_path is not None and str(lora_path).strip():
            from .h3_turbo_lora_router import load_h3_turbo_lora
            turbo_lora = load_h3_turbo_lora(lora_path, strength=lora_strength)
        if mystic_lora_path is not None and str(mystic_lora_path).strip():
            from .h3_mystic_lora import MysticV5LoRA
            mystic_lora = MysticV5LoRA(mystic_lora_path, strength=mystic_lora_strength)
            mystic_info = mystic_lora.summary()
            mystic_size_gib = mystic_lora.path.stat().st_size / (1024 ** 3)
            print(
                f"[H3 Mystic-V5 LoRA] validated {mystic_info['file']}: "
                f"{mystic_size_gib:.2f} GiB, {mystic_info['tensor_count']} tensors, "
                f"{mystic_info['transformer_blocks']} transformer blocks, "
                f"rank={mystic_info['rank']}, strength={mystic_info['strength']:g}, "
                f"global_targets={len(mystic_info['global_audio_targets'])}",
                flush=True,
            )
        if turbo_lora is not None and mystic_lora is not None:
            from .h3_multi_lora import H3CombinedLoRA
            lora = H3CombinedLoRA(turbo_lora, mystic_lora)
        else:
            lora = turbo_lora or mystic_lora

        if stage_callback is not None:
            stage_callback("Loading FL2VA transformer")
        model = self._get_model()
        def report_progress(completed: int, total: int) -> None:
            if self._cancel_event.is_set():
                raise GenerationCancelled("Generation cancelled at a transformer-block boundary.")
            if progress_callback is not None:
                progress_callback(completed, total)
        try:
            sampled = model.generate(
                text_states=text_states,
                width=width,
                height=height,
                frames=frames,
                fps=fps,
                steps=steps,
                seed=seed,
                video_shift=video_shift,
                audio_shift=audio_shift,
                sampler=sampler,
                keyframes=keyframes,
                trim_working_set=trim_working_set,
                trim_interval_blocks=trim_interval_blocks,
                keep_hidden_on_cuda=keep_hidden_on_cuda,
                use_triton_attention=use_triton_attention,
                mlp_chunk_rows=mlp_chunk_rows,
                sparse_video_budget=sparse_video_budget,
                sparse_video_budget_fixed=sparse_video_budget_fixed,
                profile_transformer=profile_transformer,
                cuda_row_tile=cuda_row_tile,
                lora=lora,
                progress_callback=report_progress,
            )
        finally:
            # Never retain the transformer between requests, including failed
            # or cancelled sampling runs. The VAE stages start only after this
            # mapping and its CPU block descriptors have been released.
            self.close()
            del model
            gc.collect()
        del text_states, keyframes
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled after FL2VA sampling.")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        base = self.output_dir / f"h3_{stamp}_{seed}"
        wav_path = base.with_suffix(".wav")
        mp4_path = base.with_suffix(".mp4")

        if stage_callback is not None:
            stage_callback("Decoding generated video")
        video_decoder = H3VideoDecoder(self.video_vae_path)
        try:
            video_frames = video_decoder.decode(sampled["video_latent"])
            video_cuda_memory = video_decoder.last_cuda_memory
            video_host_memory = video_decoder.last_host_memory
        finally:
            video_decoder.close()
        del sampled["video_latent"]
        if self._cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled after video decoding.")

        if stage_callback is not None:
            stage_callback("Decoding generated audio")
        audio_decoder = H3AudioDecoder(self.audio_vae_path)
        try:
            waveform = audio_decoder.decode(sampled["audio_latent"])
            audio_host_memory = audio_decoder.last_host_memory
            audio_decoder.save_wav(waveform, wav_path)
        finally:
            audio_decoder.close()
        del sampled["audio_latent"], waveform
        if self._cancel_event.is_set():
            wav_path.unlink(missing_ok=True)
            raise GenerationCancelled("Generation cancelled after audio decoding.")

        if stage_callback is not None:
            stage_callback("Muxing generated audio/video window")
        mux_video_audio(video_frames, wav_path, fps, mp4_path)
        del video_frames
        if self._cancel_event.is_set():
            mp4_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)
            raise GenerationCancelled("Generation cancelled after media assembly.")

        return {
            "video_path": str(mp4_path),
            "audio_path": str(wav_path),
            "elapsed_seconds": sampled["elapsed_seconds"],
            "video_latent_shape": sampled["video_latent_shape"],
            "audio_latent_shape": sampled["audio_latent_shape"],
            "frames": sampled["frames"],
            "width": sampled["width"],
            "height": sampled["height"],
            "fps": sampled["fps"],
            "steps": sampled["steps"],
            "lora": lora.summary() if lora is not None else None,
            "stream_memory": sampled["stream_memory"],
            "memory": {
                "sampler_cuda": sampled["cuda_memory"],
                "sampler_host": sampled["host_memory"],
                "video_vae_cuda": video_cuda_memory,
                "video_vae_host": video_host_memory,
                "audio_vae_host": audio_host_memory,
            },
        }
