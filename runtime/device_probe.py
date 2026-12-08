from __future__ import annotations

import shutil
import importlib.util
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
    exists = path.is_file()
    return {
        "path": str(path), "configured": True, "exists": exists,
        "size_bytes": path.stat().st_size if exists else None,
        "expected": expected,
    }


def _probe_video_vae(path: Path) -> dict[str, Any]:
    result = _file_status(path, "MiniMax H3 INT8 ConvRot video VAE safetensors")
    if not result["exists"]:
        result.update({"compatible": False, "format": "missing"})
        return result
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        required = {
            "encoder.conv_in.weight",
            "decoder.x_embedder.weight",
            "decoder.transformer_blocks.0.attn.to_qkv.weight",
            "decoder.proj_out.weight",
        }
        markers = [k for k in keys if k.endswith(".comfy_quant")]
        scales = [k for k in keys if k.endswith(".weight_scale")]
        try:
            from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
            kitchen = True
        except Exception:
            kitchen = False
        if required <= keys and markers and scales:
            result.update({
                "compatible": kitchen,
                "format": "H3 INT8 ConvRot combined VAE",
                "tensor_count": len(keys),
                "quantized_layers": len(markers),
                "runtime": "standalone TensorWiseINT8Layout",
            })
            if not kitchen:
                result["reason"] = "Install comfy-kitchen from requirements.txt for INT8 ConvRot tensor dispatch."
        else:
            missing = sorted(required - keys)
            result.update({
                "compatible": False,
                "format": "unrecognized H3 VAE safetensors",
                "reason": f"Missing required tensors or quant metadata (missing={missing[:4]}, quant_markers={len(markers)}, scales={len(scales)}).",
            })
    except Exception as exc:
        result.update({"compatible": False, "format": "unreadable",
                       "reason": f"{type(exc).__name__}: {exc}"})
    return result


def _probe_video_vae_encoder(path: Path) -> dict[str, Any]:
    result = _file_status(path, "Original MiniMax H3 video VAE encoder checkpoint")
    if not result["exists"]:
        result.update({"compatible": False, "format": "missing",
                       "reason": "I2V needs the original H3 video VAE encoder; the configured LightVAE file is decoder-only."})
        return result
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        required = {
            "encoder.conv_in.weight",
            "encoder.down.0.block.1.norm1.weight",
            "encoder.down.0.block.1.conv1.weight",
        }
        missing = sorted(required - keys)
        result.update({
            "compatible": not missing,
            "format": "Original H3 video VAE encoder" if not missing else "incomplete H3 video VAE encoder",
            "tensor_count": len(keys),
        })
        if missing:
            result["reason"] = f"Encoder checkpoint is missing required tensors: {missing[:4]}"
    except Exception as exc:
        result.update({"compatible": False, "format": "unreadable",
                       "reason": f"{type(exc).__name__}: {exc}"})
    return result


def collect_device_status(
    model_path: Path,
    qwen_path: Path | None = None,
    projection_path: Path | None = None,
    video_vae_path: Path | None = None,
    audio_vae_path: Path | None = None,
    video_vae_encoder_path: Path | None = None,
) -> dict[str, Any]:
    return {
        "torch": _probe_torch(),
        "llama_cpp": _probe_llama_cpp(),
        "ffmpeg": _probe_ffmpeg(),
        "nvidia_smi": _probe_nvidia_smi(),
        "model": _file_status(model_path, "Q3_K FL2VA GGUF"),
        "qwen": _file_status(qwen_path, "Qwen3-VL-4B-Instruct GGUF"),
        "clip_projection": _file_status(projection_path, "MiniMax H3 ClipProj-v3.1 safetensors"),
        "video_vae": _probe_video_vae(video_vae_path) if video_vae_path is not None else {
            "configured": False, "exists": False, "compatible": False
        },
        "video_vae_encoder": _probe_video_vae_encoder(video_vae_encoder_path) if video_vae_encoder_path is not None else {
            "configured": False, "exists": False, "compatible": False
        },
        "audio_vae": _file_status(audio_vae_path, "MiniMax H3 FP32 audio decoder safetensors"),
    }
