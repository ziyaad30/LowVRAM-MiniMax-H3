"""Runtime capability probe for REF2VA's Qwen3-VL vision conditioner."""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from typing import Any

from management.settings import SETTINGS


QWEN3VL_MMPROJ_PATH = Path(
    r"C:\Users\User\PycharmProjects\pythonProject\models\clip_vision\mmproj-Qwen3VL-4B-Instruct-F16.gguf"
)


def _find_qwen3vl_handler() -> tuple[Any | None, str | None]:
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
    """Inspect files and Python bindings without loading either GGUF."""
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
        from llama_cpp import Llama
        import llama_cpp.llama_cpp as binding
    except Exception as exc:
        result.update({
            "status": "LLAMA_CPP_IMPORT_FAILED",
            "import_error": f"{type(exc).__name__}: {exc}",
            "qwen3vl_handler": False,
            "layer_output_api": False,
            "mtmd_api": False,
        })
        return result

    handler, handler_module = _find_qwen3vl_handler()
    handler_accepts_projector = False
    if handler is not None:
        try:
            parameters = inspect.signature(handler.__init__).parameters.values()
            handler_accepts_projector = any(
                item.name in {"mmproj_path", "clip_model_path"} or
                item.kind == inspect.Parameter.VAR_KEYWORD
                for item in parameters
            )
        except (TypeError, ValueError):
            handler_accepts_projector = True

    mtmd_available = False
    mtmd_functions = []
    try:
        mtmd = importlib.import_module("llama_cpp.mtmd_cpp")
        mtmd_functions = [
            name for name in (
                "mtmd_init_from_file",
                "mtmd_tokenize",
                "mtmd_helper_eval_chunks",
            ) if hasattr(mtmd, name)
        ]
        mtmd_available = len(mtmd_functions) == 3
    except Exception:
        pass

    layer_output_available = hasattr(binding, "llama_get_layer_output")
    files_ready = result["language_model_exists"] and result["mmproj_exists"]
    handler_ready = handler is not None and handler_accepts_projector
    result.update({
        "llama_cpp_version": getattr(llama_cpp, "__version__", "unknown"),
        "qwen3vl_handler": handler is not None,
        "handler_module": handler_module,
        "handler_accepts_mmproj": handler_accepts_projector,
        "layer_output_api": layer_output_available,
        "mtmd_api": mtmd_available,
        "mtmd_functions": mtmd_functions,
        "status": (
            "READY_FOR_MULTIMODAL_PREFLIGHT"
            if files_ready and handler_ready and layer_output_available
            else "BINDING_SUPPORT_INCOMPLETE"
        ),
        "note": (
            "Capability detection only. A successful result does not yet prove "
            "that the REF2VA raw presentation can be evaluated and its prompt "
            "hidden states extracted without chat-template changes."
        ),
    })
    return result
