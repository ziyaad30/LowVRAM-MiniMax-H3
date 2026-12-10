"""Standalone model lifecycle for the streamed MiniMax H3 FL2VA engine."""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Callable

import torch

from .h3_engine import (
    NUM_BLOCKS,
    CUDA_ROW_TILE,
    CPU_ROW_TILE,
    TOKEN_TILE,
    QUERY_CHUNK,
    KEY_CHUNK,
    H3InferenceEngine,
    sample as run_sampling,
    validate_checkpoint,
)
from .h3_stream_linear import GGUF
from .h3_transformer_ops import H3TransformerBlock
from .memory import cuda_memory_snapshot, host_memory_snapshot


class GenerationCancelled(RuntimeError):
    """Raised at a transformer-block boundary when a generation is cancelled."""


class StandaloneH3Model:
    """Owns one mmap-backed GGUF and the 50 CPU-resident block descriptors."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"H3 Q3_K GGUF not found: {self.model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("H3 FL2VA sampling requires a working CUDA device.")

        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._closed = False
        self._active = False
        self._started_at: float | None = None

        print(f"[H3] Opening memory-mapped checkpoint: {self.model_path}", flush=True)
        self.gguf = GGUF(str(self.model_path))
        try:
            validate_checkpoint(self.gguf)
            self.blocks = torch.nn.ModuleList([
                H3TransformerBlock(
                    self.gguf,
                    block_index=index,
                    device="cpu",
                    row_tile=CUDA_ROW_TILE,
                    token_tile=TOKEN_TILE,
                    query_chunk=QUERY_CHUNK,
                    key_chunk=KEY_CHUNK,
                )
                for index in range(NUM_BLOCKS)
            ])
        except Exception:
            self.gguf.close()
            self._closed = True
            raise

        self.file_size_bytes = self.model_path.stat().st_size

    @property
    def active(self) -> bool:
        return self._active

    def cancel(self) -> None:
        self._cancel.set()

    def close(self) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError("Cannot close the H3 model while generation is active.")
            if self._closed:
                return
            self._closed = True
            self.blocks = None
            self.gguf.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[H3] Checkpoint mapping released.", flush=True)

    def generate(
        self,
        *,
        text_states: torch.Tensor,
        width: int,
        height: int,
        frames: int,
        fps: float = 24.0,
        steps: int = 4,
        seed: int = 42,
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        sampler: str = "res_multistep",
        keyframes: list[dict] | None = None,
        trim_working_set: bool = False,
        trim_interval_blocks: int = 10,
        keep_hidden_on_cuda: bool = False,
        use_triton_attention: bool = False,
        mlp_chunk_rows: int | None = None,
        sparse_video_budget: float | None = None,
        sparse_video_budget_fixed: bool = False,
        profile_transformer: bool = False,
        projection_matmul_dtype: str = "float32",
        lora=None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict:
        if width <= 0 or height <= 0 or width % 32 or height % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Frame count must be 5 + 17*n (5, 22, 39, 56, ...).")
        if not torch.isfinite(torch.tensor(float(fps))).item() or fps <= 0:
            raise ValueError("FPS must be a positive finite number.")
        if steps < 1:
            raise ValueError("At least one denoising evaluation is required.")
        if mlp_chunk_rows is not None:
            if isinstance(mlp_chunk_rows, bool) or int(mlp_chunk_rows) != mlp_chunk_rows or int(mlp_chunk_rows) <= 0:
                raise ValueError("MLP chunk rows must be a positive integer.")
            mlp_chunk_rows = int(mlp_chunk_rows)
        if video_shift <= 0 or audio_shift <= 0:
            raise ValueError("Video and audio shifts must both be positive.")
        if not 1 <= int(trim_interval_blocks) <= NUM_BLOCKS:
            raise ValueError(f"RAM trim interval must be between 1 and {NUM_BLOCKS}.")
        if text_states.ndim == 3:
            if text_states.shape[0] != 1:
                raise ValueError("Text conditioning batch size must be one.")
            text_states = text_states[0]
        if text_states.ndim != 2 or text_states.shape[1] != 5120:
            raise ValueError(f"Expected text states [tokens,5120], got {tuple(text_states.shape)}.")
        if text_states.shape[0] < 1 or not bool(torch.isfinite(text_states).all().item()):
            raise ValueError("Text conditioning is empty or contains NaN/Inf.")

        latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
        latent_h, latent_w = height // 16, width // 16
        audio_t = round(frames / float(fps) * 40.0)
        if latent_h % 2 or latent_w % 2 or audio_t <= 0:
            raise ValueError("Invalid H3 latent or audio dimensions.")

        with self._lock:
            if self._closed:
                raise RuntimeError("H3 model is closed.")
            if self._active:
                raise RuntimeError("This H3 model is already generating.")
            self._active = True
            self._cancel.clear()
            self._started_at = time.perf_counter()

        engine = None
        try:
            self.gguf.memory_stats.reset_peaks()
            def on_progress(completed: int, total: int) -> None:
                if self._cancel.is_set():
                    raise GenerationCancelled("Generation cancelled at a transformer-block boundary.")
                if progress_callback is not None:
                    progress_callback(completed, total)

            engine = H3InferenceEngine(
                gguf=self.gguf,
                text_states=text_states.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                keyframes=[] if keyframes is None else keyframes,
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                seed=seed,
                transformer_blocks=self.blocks,
                fps=float(fps),
                # The GGUF is mmap-backed. On Windows, pages touched during each
                # transformer pass can accumulate in the process working set and
                # starve the desktop. Evict those mapped pages periodically.
                trim_working_set=bool(trim_working_set),
                trim_interval_blocks=int(trim_interval_blocks),
                keep_hidden_on_cuda=bool(keep_hidden_on_cuda),
                use_triton_attention=bool(use_triton_attention),
                mlp_chunk_rows=mlp_chunk_rows,
                sparse_video_budget=sparse_video_budget,
                sparse_video_budget_fixed=sparse_video_budget_fixed,
                profile_transformer=profile_transformer,
                projection_matmul_dtype=projection_matmul_dtype,
                lora=lora,
                print_block_progress=True,
                print_memory_stats=False,
            )
            cuda_memory_snapshot(reset_peak=True)
            video_latent, audio_latent, elapsed, _, _ = run_sampling(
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
            cuda_stats = cuda_memory_snapshot()
            host_stats = host_memory_snapshot()
            stats = self.gguf.memory_stats.snapshot()
            return {
                "video_latent": video_latent.detach().cpu().contiguous(),
                "audio_latent": audio_latent.detach().cpu().contiguous(),
                "elapsed_seconds": float(elapsed),
                "video_latent_shape": list(video_latent.shape),
                "audio_latent_shape": list(audio_latent.shape),
                "stream_memory": stats,
                "cuda_memory": cuda_stats,
                "host_memory": host_stats,
                "steps": int(steps),
                "frames": int(frames),
                "width": int(width),
                "height": int(height),
                "fps": float(fps),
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
