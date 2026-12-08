"""Standalone H3 Qwen-to-ClipProj conditioning.

This is the ComfyUI-independent part of the reference text encoder. It requires
the project's llama-cpp-python build exposing llama_get_layer_output.
"""
from __future__ import annotations

import atexit
import ctypes
import gc
import os
import threading
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

try:
    from llama_cpp import Llama
    import llama_cpp.llama_cpp as binding
except Exception as exc:
    Llama = None
    binding = None
    _LLAMA_IMPORT_ERROR = exc
else:
    _LLAMA_IMPORT_ERROR = None


_ENCODER_LOCK = threading.RLock()
_CACHED_LLM = None
_CACHED_QWEN_PATH = None


def close_cached_encoder() -> None:
    global _CACHED_LLM, _CACHED_QWEN_PATH
    with _ENCODER_LOCK:
        llm = _CACHED_LLM
        _CACHED_LLM = None
        _CACHED_QWEN_PATH = None
        if llm is not None:
            try:
                llm.close()
            finally:
                del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


atexit.register(close_cached_encoder)


def load_projection(path: str | Path):
    weights = load_file(str(path), device="cpu")
    required = ("W", "mean_in", "std_in", "mean_out", "std_out", "sink_out")
    missing = [key for key in required if key not in weights]
    if missing:
        raise RuntimeError(f"ClipProj is missing tensors: {missing}")

    matrix = weights["W"].float().contiguous()
    mean_in = weights["mean_in"].float().reshape(-1).contiguous()
    std_in = weights["std_in"].float().reshape(-1).contiguous()
    mean_out = weights["mean_out"].float().reshape(-1).contiguous()
    std_out = weights["std_out"].float().reshape(-1).contiguous()
    sink_out = weights["sink_out"].float().reshape(-1).contiguous()
    del weights

    if tuple(matrix.shape) != (2560, 5120):
        raise RuntimeError(f"Unexpected ClipProj W shape: {tuple(matrix.shape)}")
    if mean_in.numel() != 2560 or std_in.numel() != 2560:
        raise RuntimeError("Invalid ClipProj input statistics")
    if mean_out.numel() != 5120 or std_out.numel() != 5120 or sink_out.numel() != 5120:
        raise RuntimeError("Invalid ClipProj output statistics")
    if not bool(torch.all(std_in != 0).item()):
        raise RuntimeError("ClipProj std_in contains zero values")
    return matrix, mean_in, std_in, mean_out, std_out, sink_out


def _get_encoder(qwen_path: str, unload_after_encode: bool, n_gpu_layers: int):
    global _CACHED_LLM, _CACHED_QWEN_PATH
    if Llama is None:
        raise RuntimeError(
            "llama-cpp-python could not be imported. Install the project's "
            "custom build with llama_get_layer_output."
        ) from _LLAMA_IMPORT_ERROR

    if unload_after_encode:
        close_cached_encoder()
        return Llama(
            model_path=qwen_path, n_ctx=512, n_batch=512,
            n_gpu_layers=n_gpu_layers, verbose=False,
        ), True

    if _CACHED_LLM is not None and _CACHED_QWEN_PATH != qwen_path:
        close_cached_encoder()
    if _CACHED_LLM is None:
        _CACHED_LLM = Llama(
            model_path=qwen_path, n_ctx=512, n_batch=512,
            n_gpu_layers=n_gpu_layers, verbose=False,
        )
        _CACHED_QWEN_PATH = qwen_path
    return _CACHED_LLM, False


@torch.inference_mode()
def encode_prompt(
    prompt: str,
    qwen_path: str | Path,
    projection_path: str | Path,
    *,
    unload_after_encode: bool = True,
    n_gpu_layers: int = -1,
) -> torch.Tensor:
    prompt = str(prompt).strip()
    qwen_path = str(Path(qwen_path).expanduser().resolve())
    projection_path = str(Path(projection_path).expanduser().resolve())
    if not prompt:
        raise ValueError("Prompt cannot be empty.")
    if not os.path.isfile(qwen_path):
        raise FileNotFoundError(f"Qwen GGUF not found: {qwen_path}")
    if not os.path.isfile(projection_path):
        raise FileNotFoundError(f"ClipProj not found: {projection_path}")
    if binding is None or not hasattr(binding, "llama_get_layer_output"):
        raise RuntimeError(
            "This runtime requires the custom llama_cpp build exposing "
            "llama_get_layer_output."
        )

    projection = load_projection(projection_path)
    matrix, mean_in, std_in, mean_out, std_out, sink_out = projection
    llm, temporary = _get_encoder(qwen_path, unload_after_encode, n_gpu_layers)
    try:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens or len(tokens) > 512:
            raise ValueError(f"Prompt must tokenize to 1–512 tokens; got {len(tokens)}.")
        llm.eval(tokens)

        token_count = ctypes.c_int32(0)
        embedding_width = ctypes.c_int32(0)
        pointer = binding.llama_get_layer_output(
            llm._ctx.ctx,
            ctypes.byref(token_count),
            ctypes.byref(embedding_width),
        )
        if not pointer:
            raise RuntimeError("llama_get_layer_output returned NULL.")
        if token_count.value != len(tokens):
            raise RuntimeError(
                f"Qwen token mismatch: {token_count.value} vs {len(tokens)}."
            )
        if embedding_width.value != 2560:
            raise RuntimeError(
                f"Expected Qwen hidden width 2560, got {embedding_width.value}."
            )

        count = token_count.value * embedding_width.value
        raw = ctypes.cast(
            pointer, ctypes.POINTER(ctypes.c_float * count)
        ).contents
        hidden_array = np.ctypeslib.as_array(raw).copy()
        hidden = torch.from_numpy(hidden_array).reshape(token_count.value, 2560)

        if not temporary:
            llm.reset()

        normalized = (hidden - mean_in) / std_in
        conditioning = (normalized @ matrix) * std_out + mean_out
        conditioning[0, :] = sink_out
        if tuple(conditioning.shape) != (len(tokens), 5120):
            raise RuntimeError(f"Unexpected H3 conditioning shape: {tuple(conditioning.shape)}")
        if not bool(torch.isfinite(conditioning).all().item()):
            raise RuntimeError("H3 conditioning contains NaN or Inf.")
        return conditioning.contiguous().unsqueeze(0).cpu()
    except Exception:
        if not temporary:
            close_cached_encoder()
        raise
    finally:
        del projection, matrix, mean_in, std_in, mean_out, std_out, sink_out
        if temporary:
            try:
                llm.close()
            finally:
                del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
