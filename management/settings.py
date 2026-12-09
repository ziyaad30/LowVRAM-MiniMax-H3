from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_MODELS_DIR = Path(r"C:\Users\User\PycharmProjects\pythonProject\models")


@dataclass(frozen=True)
class Settings:
    app_name: str = "LowVRAM MiniMax H3"
    host: str = "127.0.0.1"
    port: int = 7860
    debug: bool = False
    secret_key: str = "lowvram-h3-local"
    model_path: Path = LOCAL_MODELS_DIR / "diffusion_models" / "minimax_h3_fl2va_pruned-Q3_K.gguf"
    ref2va_model_path: Path = LOCAL_MODELS_DIR / "diffusion_models" / "minimax_h3_ref2va_pruned-Q3_K.gguf"
    qwen_model_path: Path = LOCAL_MODELS_DIR / "text_encoders" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    clip_projection_path: Path = LOCAL_MODELS_DIR / "clip_projections" / "mmh3-4b-ClipProj-v3.1.safetensors"
    video_vae_path: Path = LOCAL_MODELS_DIR / "vae" / "minimax_h3_lightvae_lite_vae_int8_convrot.safetensors"
    audio_vae_path: Path = LOCAL_MODELS_DIR / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
    output_dir: Path = ROOT_DIR / "output"
    qwen_gpu_layers: int = -1


SETTINGS = Settings()
