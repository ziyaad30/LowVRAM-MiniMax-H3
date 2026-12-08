"""Compact local preflight for H3 model and runtime prerequisites."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys

import torch

from management.settings import SETTINGS
from runtime.device_probe import _probe_video_vae
from engine.h3_engine import NUM_BLOCKS, validate_checkpoint
from engine.h3_stream_linear import GGUF, TYPE_Q3_K


def file_info(path):
    if path is None:
        return {"configured": False, "exists": False}
    path = path.expanduser()
    return {
        "configured": True,
        "exists": path.is_file(),
        "path": str(path),
        "size_bytes": path.stat().st_size if path.is_file() else None,
    }


def main() -> int:
    result = {
        "status": "ERROR",
        "gpu": {
            "cuda_available": bool(torch.cuda.is_available()),
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_total_bytes": int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available() else None,
        },
        "llama_cpp": {"available": False, "layer_output_available": False},
        "ffmpeg": shutil.which("ffmpeg"),
        "files": {
            "transformer": file_info(SETTINGS.model_path),
            "qwen": file_info(SETTINGS.qwen_model_path),
            "clip_projection": file_info(SETTINGS.clip_projection_path),
            "video_vae": _probe_video_vae(SETTINGS.video_vae_path),
            "audio_vae": file_info(SETTINGS.audio_vae_path),
        },
    }
    try:
        import llama_cpp.llama_cpp as binding
        from llama_cpp import Llama
        result["llama_cpp"] = {
            "available": Llama is not None,
            "layer_output_available": hasattr(binding, "llama_get_layer_output"),
        }
    except Exception as exc:
        result["llama_cpp"]["error"] = f"{type(exc).__name__}: {exc}"

    try:
        with GGUF(str(SETTINGS.model_path)) as gguf:
            with contextlib.redirect_stdout(io.StringIO()):
                validate_checkpoint(gguf)
            core = [
                f"blocks.{index}.{suffix}"
                for index in range(NUM_BLOCKS)
                for suffix in (
                    "attn.qkv_proj.weight", "attn.out_proj.weight",
                    "mlp.fc1.weight", "mlp.fc2.weight",
                )
            ]
            result["transformer"] = {
                "gguf_version": gguf.version,
                "tensor_count": gguf.tensor_count,
                "block_count": NUM_BLOCKS,
                "q3_k_core_matrices": sum(
                    gguf.tensors[name].ggml_type == TYPE_Q3_K for name in core
                ),
                "core_matrix_count": len(core),
                "stream_tile_mib": round(gguf.stream_working_set_bytes / (1024 * 1024), 2),
                "architecture_preflight": "PASS",
            }
    except Exception as exc:
        result["transformer"] = {
            "architecture_preflight": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
        }

    required_files = all(
        item.get("exists") for item in result["files"].values()
    )
    ready = (
        result["transformer"].get("architecture_preflight") == "PASS"
        and result["transformer"].get("q3_k_core_matrices", 0) > 0
        and result["gpu"]["cuda_available"]
        and result["llama_cpp"].get("layer_output_available", False)
        and result["ffmpeg"] is not None
        and required_files
        and result["files"]["video_vae"].get("compatible", False)
    )
    result["status"] = "PASS" if ready else "INCOMPLETE"
    print(json.dumps(result, separators=(",", ":")))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
