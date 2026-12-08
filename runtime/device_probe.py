from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def _probe_torch() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    info: dict[str, Any] = {
        "available": True,
        "version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()),
    }
    if info["cuda_available"]:
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_total_bytes"] = int(props.total_memory)
            info["vram_allocated_bytes"] = int(torch.cuda.memory_allocated(0))
            info["vram_reserved_bytes"] = int(torch.cuda.memory_reserved(0))
        except Exception as exc:
            info["probe_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _probe_llama_cpp() -> dict[str, Any]:
    try:
        import llama_cpp.llama_cpp as binding
        from llama_cpp import Llama
        return {
            "available": Llama is not None,
            "layer_output_available": hasattr(binding, "llama_get_layer_output"),
        }
    except Exception as exc:
        return {"available": False, "layer_output_available": False,
                "error": f"{type(exc).__name__}: {exc}"}


def _probe_ffmpeg() -> dict[str, Any]:
    executable = shutil.which("ffmpeg")
    return {"available": executable is not None, "path": executable}


def _probe_nvidia_smi() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False}
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=False,
        )
        if result.returncode != 0:
            return {"available": True, "error": result.stderr.strip()[:300]}
        return {"available": True, "summary": result.stdout.strip().splitlines()[:2]}
    except Exception as exc:
        return {"available": True, "error": f"{type(exc).__name__}: {exc}"}


def _file_status(path: Path | None, expected: str) -> dict[str, Any]:
    if path is None:
        return {"path": None, "configured": False, "exists": False, "expected": expected}
    path = Path(path).expanduser()
    return {
        "path": str(path), "configured": True, "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "expected": expected,
    }


def collect_device_status(
    model_path: Path,
    qwen_path: Path | None = None,
    projection_path: Path | None = None,
    video_vae_path: Path | None = None,
    audio_vae_path: Path | None = None,
) -> dict[str, Any]:
    return {
        "torch": _probe_torch(),
        "llama_cpp": _probe_llama_cpp(),
        "ffmpeg": _probe_ffmpeg(),
        "nvidia_smi": _probe_nvidia_smi(),
        "model": _file_status(model_path, "Q3_K FL2VA GGUF"),
        "qwen": _file_status(qwen_path, "Qwen GGUF with llama_get_layer_output support"),
        "clip_projection": _file_status(projection_path, "H3 ClipProj-v3.1 safetensors"),
        "video_vae": _file_status(video_vae_path, "MiniMax H3 LightVAE-Lite INT8 ConvRot safetensors"),
        "audio_vae": _file_status(audio_vae_path, "MiniMax H3 FP32 audio decoder safetensors"),
    }
