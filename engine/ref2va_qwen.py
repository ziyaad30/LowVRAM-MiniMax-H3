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
    """Load Qwen + mmproj with partial CUDA offload and verify vision/M-RoPE."""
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

    # The image encoder runs after the H3 image VAE has been closed, so
    # Qwen can use CUDA without competing with the VAE or REF2VA transformer.
    qwen_gpu_layers = 25
    llm = Llama(
        model_path=str(model_path),
        n_ctx=512,
        n_batch=128,
        n_gpu_layers=qwen_gpu_layers,
        verbose=False,
    )
    mtmd_ctx = None
    try:
        params = mtmd.mtmd_context_params_default()
        params.use_gpu = True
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
            "load_device": "CUDA + CPU offload",
            "n_gpu_layers": qwen_gpu_layers,
            "mmproj_gpu": True,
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
        del llm
        # Qwen and the vision mmproj are deliberately short-lived. Return all
        # CUDA allocations before ClipProj or the REF2VA checkpoint is loaded.
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()



def run_ref2va_qwen_image_test(
    prompt: str, prepared_images: list[Any], *, include_states: bool = False
) -> dict[str, Any]:
    """Evaluate Qwen3-VL text + prepared reference images and capture all prompt states.

    Images must already be RGB Scalerack-prepared objects. The MTMD helper handles
    Qwen M-RoPE image positions; hidden states are copied immediately after each
    text/image chunk so the final tensor covers the complete multimodal prompt.
    """
    import ctypes
    import io
    import time

    import numpy as np
    from PIL import Image

    prompt = str(prompt).strip()
    if not prompt:
        raise ValueError("Enter a text prompt for the Qwen image-conditioning test.")
    if not prepared_images or len(prepared_images) > 9:
        raise ValueError("Provide between 1 and 9 prepared reference images.")
    if any(not isinstance(item, Image.Image) or item.mode != "RGB" for item in prepared_images):
        raise TypeError("Qwen expects the shared RGB Scalerack-prepared images.")

    started = time.perf_counter()
    model_path = Path(SETTINGS.qwen_model_path).expanduser()
    mmproj_path = QWEN3VL_MMPROJ_PATH.expanduser()
    if not model_path.is_file() or not mmproj_path.is_file():
        raise FileNotFoundError("Qwen GGUF or vision mmproj path does not exist.")

    from llama_cpp import Llama, llama_cpp
    from llama_cpp import llama_cpp as binding
    mtmd = importlib.import_module("llama_cpp.mtmd_cpp")
    if not hasattr(binding, "llama_get_layer_output"):
        raise RuntimeError("Custom llama_get_layer_output API is missing.")

    # The H3 reference VAE has already been closed by the pipeline. Give Qwen
    # a staged CUDA window, with 25 transformer layers offloaded. The full
    # image chunk must fit in one decode micro-batch so layer-output capture
    # returns every image position, not merely the final 504-row slice.
    qwen_gpu_layers = 25
    capture_batch = 2048
    llm = Llama(
        model_path=str(model_path), n_ctx=4096,
        n_batch=capture_batch, n_ubatch=capture_batch,
        n_gpu_layers=qwen_gpu_layers, verbose=False,
    )
    mtmd_ctx = None
    chunks = None
    bitmaps = []
    try:
        params = mtmd.mtmd_context_params_default()
        params.use_gpu = True
        params.print_timings = False
        params.n_threads = max(1, min(8, int(getattr(llm, "n_threads", 4))))
        mtmd_ctx = mtmd.mtmd_init_from_file(str(mmproj_path).encode("utf-8"),
                                             llm._model.model, params)
        if not mtmd_ctx:
            raise RuntimeError("MTMD could not initialize the Qwen vision context.")
        if not mtmd.mtmd_support_vision(mtmd_ctx) or not mtmd.mtmd_decode_use_mrope(mtmd_ctx):
            raise RuntimeError("Loaded Qwen context does not support vision + M-RoPE.")

        marker = mtmd.mtmd_default_marker().decode("utf-8")
        template_text = llm.metadata.get("tokenizer.chat_template")
        if not isinstance(template_text, str) or not template_text.strip():
            raise RuntimeError("Qwen GGUF has no tokenizer.chat_template metadata.")
        try:
            import jinja2
            from jinja2.ext import loopcontrols
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            env = ImmutableSandboxedEnvironment(
                loader=jinja2.BaseLoader(),
                trim_blocks=True,
                lstrip_blocks=True,
                extensions=[loopcontrols],
            )
            template = env.from_string(template_text)
            media_url = "ref2va-local-image://reference"
            # Match the earlier H3 REF2VA presentation: label each image in
            # order, attach its image chunk, then append the user's generation prompt.
            parts = []
            for image_index, _ in enumerate(prepared_images, start=1):
                parts.append({"type": "text", "text": f"<Picture {image_index}>:"})
                parts.append({"type": "image_url", "image_url": media_url})
            parts.append({"type": "text", "text": prompt})
            converted = []
            for part in parts:
                if part.get("type") == "image_url":
                    converted.append({"type": "text", "text": marker})
                else:
                    converted.append(part)
            messages = [{"role": "user", "content": converted}]
            rendered = template.render(
                messages=messages, add_generation_prompt=True,
                eos_token=llm.detokenize([llm.token_eos()]).decode("utf-8", errors="ignore"),
                bos_token=llm.detokenize([llm.token_bos()]).decode("utf-8", errors="ignore"),
                tools=[], functions=None, function_call=None, tool_choice=None,
                raise_exception=lambda message: (_ for _ in ()).throw(ValueError(message)),
                strftime_now=Jinja2ChatFormatter.strftime_now,
            )
        except Exception as exc:
            raise RuntimeError(f"Could not render the Qwen3-VL chat template: {exc}") from exc

        for prepared in prepared_images:
            rgb = np.asarray(prepared, dtype=np.uint8).copy()
            raw = (ctypes.c_uint8 * int(rgb.size)).from_buffer(rgb)
            bitmap = mtmd.mtmd_bitmap_init(prepared.width, prepared.height, raw)
            if not bitmap:
                raise RuntimeError("MTMD could not create a bitmap from a prepared RGB image.")
            bitmaps.append(bitmap)

        input_text = mtmd.mtmd_input_text()
        input_text.text = rendered.encode("utf-8")
        input_text.add_special = True
        input_text.parse_special = True
        chunks = mtmd.mtmd_input_chunks_init()
        if not chunks:
            raise RuntimeError("MTMD could not allocate input chunks.")
        bitmap_array = (mtmd.mtmd_bitmap_p_ctypes * len(bitmaps))(*bitmaps)
        tokenized = mtmd.mtmd_tokenize(mtmd_ctx, chunks, ctypes.byref(input_text),
                                        bitmap_array, len(bitmaps))
        if tokenized != 0:
            raise RuntimeError(f"MTMD tokenization failed with code {tokenized}.")

        llm.reset()
        captured = []
        tag_parts = []
        chunk_report = []
        n_chunks = int(mtmd.mtmd_input_chunks_size(chunks))
        for index in range(n_chunks):
            chunk = mtmd.mtmd_input_chunks_get(chunks, index)
            if not chunk:
                continue
            kind = int(mtmd.mtmd_input_chunk_get_type(chunk))
            if kind == mtmd.MTMD_INPUT_CHUNK_TYPE_TEXT:
                count = ctypes.c_size_t(0)
                token_ptr = mtmd.mtmd_input_chunk_get_tokens_text(chunk, ctypes.byref(count))
                tokens = [int(token_ptr[j]) for j in range(count.value)] if token_ptr and count.value else []
                if tokens:
                    if llm.n_tokens + len(tokens) > llm.n_ctx():
                        raise RuntimeError("Multimodal prompt exceeds the 4096-token Qwen context.")
                    llm.eval(tokens)
                    chunk_tokens = len(tokens)
                    chunk_name = "text"
                else:
                    continue
            elif kind == mtmd.MTMD_INPUT_CHUNK_TYPE_IMAGE:
                chunk_tokens = int(mtmd.mtmd_input_chunk_get_n_tokens(chunk))
                if llm.n_tokens + chunk_tokens > llm.n_ctx():
                    raise RuntimeError("Multimodal prompt exceeds the 4096-token Qwen context.")
                new_past = llama_cpp.llama_pos(0)
                code = mtmd.mtmd_helper_eval_chunk_single(
                    mtmd_ctx, llm._ctx.ctx, chunk,
                    llama_cpp.llama_pos(llm.n_tokens), llama_cpp.llama_seq_id(0),
                    llm.n_batch, False, ctypes.byref(new_past))
                if code != 0:
                    raise RuntimeError(f"Qwen image chunk {index + 1} evaluation failed ({code}).")
                llm.n_tokens = int(new_past.value)
                chunk_name = "image"
            else:
                raise RuntimeError(f"Unexpected MTMD chunk type {kind} in image-only test.")

            n_out = ctypes.c_int32(0)
            width = ctypes.c_int32(0)
            pointer = binding.llama_get_layer_output(llm._ctx.ctx, ctypes.byref(n_out),
                                                      ctypes.byref(width))
            if not pointer:
                raise RuntimeError(f"Hidden-state capture returned NULL after {chunk_name} chunk.")
            if width.value != 2560:
                raise RuntimeError(f"Expected Qwen hidden width 2560, got {width.value}.")
            if n_out.value != chunk_tokens:
                raise RuntimeError(
                    f"Hidden-state capture incomplete after {chunk_name} chunk: "
                    f"{n_out.value} rows for {chunk_tokens} input positions.")
            total = int(n_out.value * width.value)
            raw_states = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_float * total)).contents
            state_array = np.ctypeslib.as_array(raw_states).copy().reshape(n_out.value, width.value)
            if not np.isfinite(state_array).all():
                raise RuntimeError("Qwen hidden states contain NaN or Inf.")
            captured.append(state_array)
            # H3 modality IDs: video=0, text=1. Qwen image patch rows
            # remain explicitly tagged as visual conditioning tokens.
            tag_parts.append(np.full(
                int(n_out.value), 0 if chunk_name == "image" else 1,
                dtype=np.int64,
            ))
            chunk_report.append({"type": chunk_name, "hidden_rows": int(n_out.value)})

        if not captured:
            raise RuntimeError("Qwen produced no prompt hidden states.")
        hidden = np.concatenate(captured, axis=0)
        expected_rows = sum(item["hidden_rows"] for item in chunk_report)
        if hidden.shape != (expected_rows, 2560):
            raise RuntimeError("Captured multimodal prompt hidden-state shape is inconsistent.")
        result = {
            "status": "PASS",
            "stage": "Qwen3-VL multimodal image evaluation + hidden-state capture",
            "load_device": "CUDA + CPU offload",
            "n_gpu_layers": qwen_gpu_layers,
            "n_batch": capture_batch,
            "n_ubatch": capture_batch,
            "mmproj_gpu": True,
            "vision_supported": True,
            "mrope_supported": True,
            "reference_count": len(prepared_images),
            "prepared_image_sizes": [list(image.size) for image in prepared_images],
            "chat_template": "Qwen GGUF tokenizer.chat_template",
            "chunk_count": len(chunk_report),
            "chunks": chunk_report,
            "hidden_state_shape": [int(hidden.shape[0]), int(hidden.shape[1])],
            "hidden_state_dtype": str(hidden.dtype),
            "hidden_states_finite": True,
            "full_prompt_capture": True,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "note": (
                "Raw Qwen states captured. H3 ClipProj conversion is performed "
                "by the REF2VA conditioning adapter; transformer sampling is separate."
            ),
        }
        if include_states:
            import torch
            result["_hidden_states"] = torch.from_numpy(hidden.copy()).contiguous()
            result["_text_token_tags"] = torch.from_numpy(
                np.concatenate(tag_parts).astype(np.int64, copy=False)
            )
        return result
    finally:
        if chunks:
            mtmd.mtmd_input_chunks_free(chunks)
        for bitmap in bitmaps:
            mtmd.mtmd_bitmap_free(bitmap)
        if mtmd_ctx:
            mtmd.mtmd_free(mtmd_ctx)
        try:
            llm.close()
        finally:
            del llm
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
