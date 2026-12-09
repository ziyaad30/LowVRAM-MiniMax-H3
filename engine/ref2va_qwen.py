"""Runtime capability probe for REF2VA's Qwen3-VL MTMD path.

llama-cpp-python 0.3.17 uses direct libmtmd bindings; a model-specific
Qwen3VLChatHandler is not required for this route.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from management.settings import SETTINGS


QWEN3VL_MMPROJ_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\clip_vision\mmproj-Qwen3VL-4B-Instruct-F16.gguf"
)

# Functions required to build a direct MTMD image-input path. The 0.3.17
# binding exposes single-chunk evaluation, not mtmd_helper_eval_chunks().
_REQUIRED_MTMD_FUNCTIONS = (
    "mtmd_init_from_file",
    "mtmd_tokenize",
    "mtmd_bitmap_init",
    "mtmd_input_chunks_init",
    "mtmd_input_chunks_get",
    "mtmd_input_chunk_get_type",
    "mtmd_input_chunk_get_tokens_text",
    "mtmd_helper_eval_chunk_single",
    "mtmd_support_vision",
    "mtmd_decode_use_mrope",
    "mtmd_free",
)


def _find_qwen3vl_handler() -> tuple[Any | None, str | None]:
    """Legacy handler discovery; direct MTMD does not depend on this."""
    for module_name in (
        "llama_cpp.llama_multimodal",
        "llama_cpp.llama_chat_format",
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        handler = getattr(module, "Qwen3VLChatHandler", None)
        if handler is not None:
            return handler, module_name
    return None, None


def inspect_ref2va_qwen_support() -> dict[str, Any]:
    """Inspect installed files and Python MTMD bindings without loading models."""
    model_path = Path(SETTINGS.qwen_model_path).expanduser()
    mmproj_path = QWEN3VL_MMPROJ_PATH.expanduser()
    result: dict[str, Any] = {
        "language_model_exists": model_path.is_file(),
        "mmproj_exists": mmproj_path.is_file(),
        "language_model": model_path.name,
        "mmproj": mmproj_path.name,
        "mmproj_path": str(mmproj_path),
    }
    try:
        import llama_cpp
        from llama_cpp import llama_cpp as binding
        mtmd = importlib.import_module("llama_cpp.mtmd_cpp")
    except Exception as exc:
        result.update({
            "status": "LLAMA_CPP_IMPORT_FAILED",
            "import_error": f"{type(exc).__name__}: {exc}",
            "layer_output_api": False,
            "mtmd_api": False,
            "missing_mtmd_functions": list(_REQUIRED_MTMD_FUNCTIONS),
        })
        return result

    handler, handler_module = _find_qwen3vl_handler()
    available_mtmd = [
        name for name in _REQUIRED_MTMD_FUNCTIONS if hasattr(mtmd, name)
    ]
    missing_mtmd = [
        name for name in _REQUIRED_MTMD_FUNCTIONS if not hasattr(mtmd, name)
    ]
    layer_output_available = hasattr(binding, "llama_get_layer_output")
    mtmd_available = not missing_mtmd
    files_ready = result["language_model_exists"] and result["mmproj_exists"]

    result.update({
        "llama_cpp_version": getattr(llama_cpp, "__version__", "unknown"),
        "qwen3vl_handler": handler is not None,
        "handler_module": handler_module,
        "handler_required": False,
        "layer_output_api": layer_output_available,
        "mtmd_api": mtmd_available,
        "mtmd_functions": available_mtmd,
        "missing_mtmd_functions": missing_mtmd,
        "status": (
            "DIRECT_MTMD_BINDINGS_AVAILABLE"
            if files_ready and mtmd_available and layer_output_available
            else "BINDING_SUPPORT_INCOMPLETE"
        ),
        "note": (
            "This is a binding and file check only. The direct MTMD route does "
            "not require Qwen3VLChatHandler. Model/mmproj loading, vision "
            "capability, Qwen M-RoPE chunk evaluation, and hidden-state capture "
            "still require a runtime preflight."
        ),
        "runtime_preflight_required": True,
    })
    return result


def run_ref2va_qwen_runtime_preflight() -> dict[str, Any]:
    """Load Qwen + mmproj on CPU and verify MTMD reports Qwen vision/M-RoPE."""
    import time

    started = time.perf_counter()
    model_path = Path(SETTINGS.qwen_model_path).expanduser()
    mmproj_path = QWEN3VL_MMPROJ_PATH.expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"Qwen language GGUF not found: {model_path}")
    if not mmproj_path.is_file():
        raise FileNotFoundError(f"Qwen vision mmproj not found: {mmproj_path}")

    from llama_cpp import Llama
    mtmd = importlib.import_module("llama_cpp.mtmd_cpp")

    # CPU-only preflight avoids taking VRAM away from the H3 VAE/transformer.
    llm = Llama(
        model_path=str(model_path),
        n_ctx=512,
        n_batch=128,
        n_gpu_layers=0,
        verbose=False,
    )
    mtmd_ctx = None
    try:
        params = mtmd.mtmd_context_params_default()
        params.use_gpu = False
        params.print_timings = False
        mtmd_ctx = mtmd.mtmd_init_from_file(
            str(mmproj_path).encode("utf-8"),
            llm._model.model,
            params,
        )
        if not mtmd_ctx:
            raise RuntimeError("mtmd_init_from_file returned NULL for the Qwen mmproj.")
        vision = bool(mtmd.mtmd_support_vision(mtmd_ctx))
        mrope = bool(mtmd.mtmd_decode_use_mrope(mtmd_ctx))
        if not vision:
            raise RuntimeError("The loaded mmproj does not report vision support.")
        if not mrope:
            raise RuntimeError("The loaded Qwen vision context does not report M-RoPE.")
        return {
            "status": "LOADED_VISION_MROPE_OK",
            "language_model": model_path.name,
            "mmproj": mmproj_path.name,
            "load_device": "CPU",
            "vision_supported": vision,
            "mrope_supported": mrope,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "hidden_state_capture_tested": False,
            "note": "Model and mmproj load successfully. Image chunk evaluation and full prompt hidden-state capture are the next test.",
        }
    finally:
        if mtmd_ctx:
            mtmd.mtmd_free(mtmd_ctx)
        llm.close()
