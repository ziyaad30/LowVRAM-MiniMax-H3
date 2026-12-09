"""Separate image-reference REF2VA engine built on the shared H3 block kernels."""
from __future__ import annotations

import gc
import math
import time
from typing import Callable

import numpy as np
import torch

from .h3_adaln import AUDIO, TEXT, VIDEO
from .h3_engine import (
    AUDIO_CHANNELS,
    CUDA_ROW_TILE,
    CPU_ROW_TILE,
    DEFAULT_FPS,
    HIDDEN_SIZE,
    NUM_BLOCKS,
    PATCH_SIZE,
    TOKEN_TILE,
    QUERY_CHUNK,
    KEY_CHUNK,
    VISUAL_COND_TIMESTEP,
    H3InferenceEngine,
    sample as run_h3_sampling,
)
from .h3_stream_linear import GGUF
from .h3_transformer_ops import H3TransformerBlock
from .memory import cuda_memory_snapshot, host_memory_snapshot
from .model import GenerationCancelled, StandaloneH3Model
from .ref2va_images import build_ref2va_image_layout, patchify_reference_latent


class Ref2VAInferenceEngine(H3InferenceEngine):
    """H3 transformer execution with REF2VA's ordered image-reference layout.

    Qwen image-token hidden states stay in the multimodal prefix with VIDEO
    modality tags. Independently VAE-encoded reference rows follow that prefix,
    then generated audio rows, then generated video rows.
    """

    def __init__(
        self,
        *,
        gguf: GGUF,
        text_states: torch.Tensor,
        text_token_tags: torch.Tensor,
        reference_latents: list[torch.Tensor],
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        seed: int,
        transformer_blocks: torch.nn.ModuleList,
        fps: float = DEFAULT_FPS,
        trim_working_set: bool = True,
        trim_interval_blocks: int = 10,
        keep_hidden_on_cuda: bool = False,
        sparse_video_budget: float = 0.30,
    ):
        if text_states.ndim != 2 or text_states.shape[1] != 5120:
            raise ValueError("REF2VA conditioning must have shape [tokens,5120].")
        if text_token_tags.shape != (text_states.shape[0],):
            raise ValueError("Qwen modality tags must match conditioning rows.")
        if not reference_latents or len(reference_latents) > 9:
            raise ValueError("REF2VA requires between 1 and 9 image reference latents.")
        if not bool(torch.isfinite(text_states).all().item()):
            raise ValueError("REF2VA text/vision conditioning contains NaN or Inf.")

        # Reuse the validated streamed block operators, projections and AdaLN.
        # The temporary FL2VA layout is replaced below before any sampling.
        super().__init__(
            gguf=gguf,
            text_states=text_states,
            keyframes=[],
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=audio_t,
            seed=seed,
            transformer_blocks=transformer_blocks,
            fps=fps,
            trim_working_set=trim_working_set,
            trim_interval_blocks=trim_interval_blocks,
            keep_hidden_on_cuda=keep_hidden_on_cuda,
            use_triton_attention=False,
            sparse_video_budget=sparse_video_budget,
            print_block_progress=True,
            print_memory_stats=False,
        )

        layout = build_ref2va_image_layout(
            text_token_tags=text_token_tags.detach().cpu().long(),
            reference_latent_shapes=[tuple(latent.shape) for latent in reference_latents],
            target_latent_frames=latent_t,
            target_latent_height=latent_h,
            target_latent_width=latent_w,
            target_audio_latents=audio_t,
            patch_size=PATCH_SIZE,
        )
        audio_start, audio_end = layout["audio_segment"]
        video_start, video_end = layout["target_video_segment"]
        layout.update({
            "seq_len": int(layout["sequence_length"]),
            "audio_start": int(audio_start),
            "audio_end": int(audio_end),
            "video_start": int(video_start),
            "video_end": int(video_end),
            "audio_count": int(audio_end - audio_start),
            "video_count": int(video_end - video_start),
            "latent_t": int(latent_t),
            "latent_h": int(latent_h),
            "latent_w": int(latent_w),
            "audio_t": int(audio_t),
            "keyframe_segments": list(layout["reference_segments"]),
            "keyframe_audio_segments": [],
            "segments": (
                [(0, int(text_states.shape[0]), "multimodal_prefix")]
                + [(int(a), int(b), "reference_image") for a, b in layout["reference_segments"]]
                + [(int(audio_start), int(audio_end), "audio")]
                + [(int(video_start), int(video_end), "video")]
            ),
        })
        if layout["position_ids"].shape != (layout["seq_len"], 3):
            raise RuntimeError("REF2VA position layout has an invalid shape.")
        if layout["token_tags"].numel() != layout["seq_len"]:
            raise RuntimeError("REF2VA modality-tag count does not match sequence length.")

        self.layout = layout
        self.position_ids = layout["position_ids"]
        self.ref2va_text_token_tags = text_token_tags.detach().cpu().long().contiguous()
        self.keyframe_audio_embeds = []
        self.keyframe_embeds = []

        # VAE reference rows are fixed visual context. Apply the same near-clean
        # visual conditioning augmentation used by the validated H3 guide path.
        for index, (latent, (start, end)) in enumerate(
            zip(reference_latents, layout["reference_segments"])
        ):
            rows = patchify_reference_latent(latent.detach().float().cpu())
            generator = torch.Generator(device="cpu").manual_seed(int(seed) + index)
            noise = torch.randn(rows.shape, generator=generator, dtype=torch.float32)
            rows = VISUAL_COND_TIMESTEP * rows + (1.0 - VISUAL_COND_TIMESTEP) * noise
            embedded = self.video_projection(rows).contiguous()
            if embedded.shape != (int(end - start), HIDDEN_SIZE):
                raise RuntimeError(
                    f"REF2VA reference {index + 1} embedding shape mismatch: "
                    f"{tuple(embedded.shape)}."
                )
            self.keyframe_embeds.append(embedded)
            del rows, noise, embedded

        if len(self.keyframe_embeds) != len(layout["keyframe_segments"]):
            raise RuntimeError("REF2VA reference embeddings do not match layout segments.")
        print("\nPacked REF2VA image-reference layout", flush=True)
        for start, end, kind in layout["segments"]:
            print(f"  {kind:<18} [{start:>6}, {end:>6}) rows={end-start}", flush=True)
        print(f"  total sequence rows: {layout['seq_len']}", flush=True)

    def _build_timestep_indices(self, sigma_video: float, sigma_audio: float):
        t_video = 1.0 - float(sigma_video)
        t_audio = 1.0 - float(sigma_audio)
        t_condition = max(t_video, VISUAL_COND_TIMESTEP)
        unique = sorted({t_video, t_audio, t_condition})
        lookup = {value: index for index, value in enumerate(unique)}

        tags = self.layout["token_tags"].detach().cpu().numpy().astype(np.int64, copy=False)
        row_ids = np.arange(tags.size, dtype=np.int64)
        timestep_indices = np.full(tags.shape, lookup[t_video], dtype=np.int64)

        # Qwen's image-token rows and the VAE reference rows are fixed visual
        # context. Prompt text remains TEXT; generated audio/video use live sigmas.
        visual_context = (tags == VIDEO) & (row_ids < self.layout["video_start"])
        audio_rows = tags == AUDIO
        target_video_rows = (tags == VIDEO) & (row_ids >= self.layout["video_start"])
        timestep_indices[visual_context] = lookup[t_condition]
        timestep_indices[audio_rows] = lookup[t_audio]
        timestep_indices[target_video_rows] = lookup[t_video]

        if tags.shape != (self.layout["seq_len"],):
            raise RuntimeError("REF2VA timestep tags do not match packed sequence.")
        if int(audio_rows.sum()) != self.layout["audio_count"]:
            raise RuntimeError("REF2VA target audio modality rows are misaligned.")
        if int(target_video_rows.sum()) != self.layout["video_count"]:
            raise RuntimeError("REF2VA target video modality rows are misaligned.")

        final_indices = np.concatenate((
            np.full(self.layout["audio_count"], lookup[t_audio], dtype=np.int64),
            np.full(self.layout["video_count"], lookup[t_video], dtype=np.int64),
        ))
        return (
            np.asarray(unique, dtype=np.float32),
            timestep_indices,
            tags,
            final_indices,
        )


class Ref2VAModel(StandaloneH3Model):
    """REF2VA checkpoint lifecycle; FL2VA app and pipeline remain untouched."""

    def generate(
        self,
        *,
        text_states: torch.Tensor,
        text_token_tags: torch.Tensor,
        reference_latents: list[torch.Tensor],
        width: int,
        height: int,
        frames: int,
        fps: float = DEFAULT_FPS,
        steps: int = 4,
        seed: int = 42,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        sampler: str = "res_multistep",
        trim_working_set: bool = True,
        trim_interval_blocks: int = 10,
        keep_hidden_on_cuda: bool = False,
        sparse_video_budget: float = 0.30,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict:
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Frame count must be 5 + 17*n (5, 22, 39, 56, ...).")
        if not math.isfinite(float(fps)) or fps <= 0:
            raise ValueError("FPS must be a positive finite number.")
        if steps < 1:
            raise ValueError("At least one denoising evaluation is required.")
        if not 1 <= int(trim_interval_blocks) <= NUM_BLOCKS:
            raise ValueError(f"RAM trim interval must be between 1 and {NUM_BLOCKS}.")
        if text_states.ndim != 2 or text_states.shape[1] != 5120:
            raise ValueError("Expected REF2VA conditioning [tokens,5120].")
        if text_token_tags.shape != (text_states.shape[0],):
            raise ValueError("Qwen modality tags must match conditioning rows.")
        if not reference_latents or len(reference_latents) > 9:
            raise ValueError("Provide between 1 and 9 reference images.")
        if not 0.05 <= float(sparse_video_budget) <= 1.0:
            raise ValueError("Kitchen video-attention budget must be between 0.05 and 1.0.")

        latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        latent_h, latent_w = height // 16, width // 16
        audio_t = round(frames / float(fps) * 40.0)
        if latent_h % 2 or latent_w % 2 or audio_t <= 0:
            raise ValueError("Invalid H3 target latent or audio dimensions.")

        with self._lock:
            if self._closed:
                raise RuntimeError("REF2VA model is closed.")
            if self._active:
                raise RuntimeError("REF2VA model is already generating.")
            self._active = True
            self._cancel.clear()
            self._started_at = time.perf_counter()

        engine = None
        try:
            self.gguf.memory_stats.reset_peaks()

            def on_progress(completed: int, total: int) -> None:
                if self._cancel.is_set():
                    raise GenerationCancelled("REF2VA cancelled at a transformer-block boundary.")
                if progress_callback is not None:
                    progress_callback(completed, total)

            engine = Ref2VAInferenceEngine(
                gguf=self.gguf,
                text_states=text_states.detach().cpu().float().contiguous(),
                text_token_tags=text_token_tags.detach().cpu().long().contiguous(),
                reference_latents=reference_latents,
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                seed=seed,
                transformer_blocks=self.blocks,
                fps=float(fps),
                trim_working_set=bool(trim_working_set),
                trim_interval_blocks=int(trim_interval_blocks),
                keep_hidden_on_cuda=bool(keep_hidden_on_cuda),
                sparse_video_budget=float(sparse_video_budget),
            )
            cuda_memory_snapshot(reset_peak=True)
            video_latent, audio_latent, elapsed, _, _ = run_h3_sampling(
                engine=engine,
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                steps=int(steps),
                seed=int(seed),
                video_shift=float(video_shift),
                audio_shift=float(audio_shift),
                progress_callback=on_progress,
                sampler=sampler,
            )
            torch.cuda.synchronize()
            return {
                "video_latent": video_latent.detach().cpu().contiguous(),
                "audio_latent": audio_latent.detach().cpu().contiguous(),
                "elapsed_seconds": float(elapsed),
                "video_latent_shape": list(video_latent.shape),
                "audio_latent_shape": list(audio_latent.shape),
                "stream_memory": self.gguf.memory_stats.snapshot(),
                "cuda_memory": cuda_memory_snapshot(),
                "host_memory": host_memory_snapshot(),
                "steps": int(steps),
                "frames": int(frames),
                "width": int(width),
                "height": int(height),
                "fps": float(fps),
                "attention_backend": "Kitchen INT8 sparse 64Q x 32KV",
                "video_attention_budget": float(sparse_video_budget),
            }
        finally:
            if engine is not None:
                del engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with self._lock:
                self._active = False
                self._started_at = None
