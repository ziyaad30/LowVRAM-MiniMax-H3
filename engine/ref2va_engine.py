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
    _h3_simple_sigmas,
    _h3_res_multistep_update,
    patchify_video,
    unpatchify_video,
    pack_audio,
    unpack_audio,
    time_shift_sigma,
    require,
)
from .h3_comfy_lora import H3ComfyTurboLoRA
from .h3_mystic_ref2va_lora import H3MysticRef2VALoRA
from .h3_ref2va_lora_stack import H3Ref2VALoRAStack
from .h3_scheduler import H3FlowScheduler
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
        lora: H3ComfyTurboLoRA | H3MysticRef2VALoRA | H3Ref2VALoRAStack | None = None,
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
            lora=lora,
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


@torch.inference_mode()
def sample_ref2va(
    engine: Ref2VAInferenceEngine,
    *,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    steps: int,
    seed: int,
    video_shift: float,
    audio_shift: float,
    progress_callback=None,
    sampler: str = "euler",
):
    """Task-labelled H3 joint sampler; preserves the validated FL2VA math."""
    if sampler not in ("euler", "res_multistep"):
        raise ValueError(f"Unsupported H3 sampler: {sampler!r}")
    if steps < 1:
        raise ValueError("At least one denoising evaluation is required.")

    if sampler == "res_multistep":
        video_sigmas = _h3_simple_sigmas(video_shift, steps)
        audio_model_sigmas = time_shift_sigma(
            video_sigmas[:-1].numpy(), video_shift, audio_shift
        )
        audio_sigmas = torch.cat((
            torch.from_numpy(np.asarray(audio_model_sigmas, dtype=np.float32)),
            torch.zeros(1, dtype=torch.float32),
        ))
        video_timesteps = 1.0 - video_sigmas[:-1]
        audio_timesteps = 1.0 - audio_sigmas[:-1]
    else:
        video_scheduler = H3FlowScheduler(shift=video_shift)
        audio_scheduler = H3FlowScheduler(shift=audio_shift)
        video_scheduler.set_timesteps(steps + 1, device="cpu")
        audio_scheduler.set_timesteps(steps + 1, device="cpu")
        video_sigmas, audio_sigmas = video_scheduler.sigmas, audio_scheduler.sigmas
        video_timesteps, audio_timesteps = video_scheduler.timesteps, audio_scheduler.timesteps

    require(video_sigmas.numel() == steps + 1, "REF2VA video schedule count mismatch")
    require(audio_sigmas.numel() == steps + 1, "REF2VA audio schedule count mismatch")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    video_latent = torch.randn(
        (1, 24, latent_t, latent_h, latent_w), generator=generator,
        dtype=torch.float32, device="cpu",
    )
    audio_latent = torch.randn(
        (1, 32, 2, audio_t), generator=generator,
        dtype=torch.float32, device="cpu",
    )

    video_roundtrip = unpatchify_video(
        patchify_video(video_latent), latent_t, latent_h // 2, latent_w // 2
    )
    audio_roundtrip = unpack_audio(pack_audio(audio_latent))
    require((video_roundtrip - video_latent).abs().max().item() == 0.0,
            "REF2VA video patchify round-trip failed")
    require((audio_roundtrip - audio_latent).abs().max().item() == 0.0,
            "REF2VA audio pack round-trip failed")
    require(bool(torch.all(video_sigmas[:-1] > video_sigmas[1:]).item()),
            "REF2VA video sigma schedule is not descending")
    require(bool(torch.all(audio_sigmas[:-1] > audio_sigmas[1:]).item()),
            "REF2VA audio sigma schedule is not descending")
    require(float(video_sigmas[-1]) == 0.0 and float(audio_sigmas[-1]) == 0.0,
            "REF2VA sigma schedules must terminate at zero")

    old_video_denoised = None
    old_audio_denoised = None
    audio_carried = None
    audio_scale = float(video_shift) / float(audio_shift)
    started = time.perf_counter()
    print("\\n========== JOINT H3 REF2VA DENOISING ==========", flush=True)
    print(f"Evaluations: {steps} · seed: {seed} · sampler: {sampler}", flush=True)

    for index in range(steps):
        sigma_video = float(video_sigmas[index].item())
        sigma_audio = float(audio_sigmas[index].item())
        mapped_audio_sigma = time_shift_sigma(sigma_video, video_shift, audio_shift)
        require(abs(float(mapped_audio_sigma) - sigma_audio) < 1e-6,
                "REF2VA video/audio sigma schedules do not match")
        video_prediction, audio_prediction = engine.forward(
            video_latent=video_latent,
            audio_latent=audio_latent,
            sigma_video=sigma_video,
            sigma_audio=sigma_audio,
            step_index=index + 1,
            total_steps=steps,
            progress_callback=progress_callback,
        )

        if sampler == "euler":
            video_latent = video_scheduler.step(
                video_prediction, video_timesteps[index], video_latent
            ).prev_sample
            audio_latent = audio_scheduler.step(
                audio_prediction, audio_timesteps[index], audio_latent
            ).prev_sample
        else:
            sigma_v, sigma_a = video_sigmas[index], audio_sigmas[index]
            x_video = video_latent.float()
            video_denoised = x_video + video_prediction.float() * sigma_v
            video_latent = _h3_res_multistep_update(
                x_video, video_denoised, old_video_denoised, video_sigmas, index
            ).to(video_latent.dtype)
            old_video_denoised = video_denoised

            x_audio = audio_latent.float()
            if audio_carried is None or index == 0 or audio_carried.shape != x_audio.shape:
                audio_carried = x_audio * (sigma_v / sigma_a)
            dy = (1.0 - audio_scale) * x_audio + (
                1.0 + (audio_scale - 1.0) * sigma_a
            ) * audio_prediction.float().neg()
            audio_denoised = audio_carried - dy * sigma_v
            audio_next_carried = _h3_res_multistep_update(
                audio_carried, audio_denoised, old_audio_denoised, video_sigmas, index
            )
            old_audio_denoised = audio_denoised
            sigma_v_next, sigma_a_next = video_sigmas[index + 1], audio_sigmas[index + 1]
            if float(sigma_v_next) == 0.0:
                audio_latent = (audio_next_carried / audio_scale).to(audio_latent.dtype)
            else:
                audio_latent = (
                    audio_next_carried * (sigma_a_next / sigma_v_next)
                ).to(audio_latent.dtype)
            audio_carried = audio_next_carried

        require(bool(torch.isfinite(video_latent).all().item()),
                f"REF2VA video latent became non-finite at step {index + 1}")
        require(bool(torch.isfinite(audio_latent).all().item()),
                f"REF2VA audio latent became non-finite at step {index + 1}")
        del video_prediction, audio_prediction
        gc.collect()

    elapsed = time.perf_counter() - started
    print(f"REF2VA joint denoising elapsed: {elapsed:.2f}s", flush=True)
    return video_latent, audio_latent, elapsed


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
        sampler: str = "euler",
        trim_working_set: bool = True,
        trim_interval_blocks: int = 10,
        keep_hidden_on_cuda: bool = False,
        sparse_video_budget: float = 0.30,
        lora: H3ComfyTurboLoRA | H3MysticRef2VALoRA | H3Ref2VALoRAStack | None = None,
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
                lora=lora,
            )
            cuda_memory_snapshot(reset_peak=True)
            video_latent, audio_latent, elapsed = sample_ref2va(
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
