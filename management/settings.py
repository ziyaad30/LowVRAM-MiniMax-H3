from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser() if raw else default


def _optional_env_path(name: str) -> Path | None:
    raw = os.getenv(name)
    return Path(raw).expanduser() if raw else None


@dataclass(frozen=True)
class Settings:
    app_name: str = "LowVRAM MiniMax H3"
    host: str = os.getenv("H3_HOST", "127.0.0.1")
    port: int = int(os.getenv("H3_PORT", "7860"))
    debug: bool = os.getenv("H3_DEBUG", "0").strip().lower() in {"1", "true", "yes"}
    secret_key: str = os.getenv("H3_SECRET_KEY", "local-development-only")
    model_path: Path = _env_path(
        "H3_MODEL_PATH",
        ROOT_DIR / "models" / "diffusion_models" / "minimax_h3_fl2va_pruned-Q3_K.gguf",
    )
    qwen_model_path: Path | None = _optional_env_path("H3_QWEN_PATH")
    clip_projection_path: Path | None = _optional_env_path("H3_CLIP_PROJECTION_PATH")
    video_vae_path: Path = _env_path(
        "H3_VIDEO_VAE_PATH",
        ROOT_DIR / "models" / "vae" / "lightvae-lite-h3-decoder.safetensors",
    )
    audio_vae_path: Path = _env_path(
        "H3_AUDIO_VAE_PATH",
        ROOT_DIR / "models" / "vae" / "minimax_h3_audio_vae_fp32.safetensors",
    )
    output_dir: Path = _env_path("H3_OUTPUT_DIR", ROOT_DIR / "output")
    qwen_gpu_layers: int = int(os.getenv("H3_QWEN_GPU_LAYERS", "-1"))


SETTINGS = Settings()
