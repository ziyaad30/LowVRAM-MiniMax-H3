"""Qwen3-VL + H3 ClipProj conditioning for image-only REF2VA."""
from __future__ import annotations

import gc
from typing import Any

import torch

from management.settings import SETTINGS
from .ref2va_qwen import run_ref2va_qwen_image_test
from .text_encoder import load_projection


@torch.inference_mode()
def encode_ref2va_conditioning(
    prompt: str,
    prepared_images: list[Any],
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return H3 5120-wide multimodal conditioning and per-row modality tags.

    The input images must be the exact RGB Scalerack-prepared objects also
    passed to Ref2VAImageEncoder. Qwen's image chunk rows are tagged VIDEO;
    surrounding prompt rows are tagged TEXT.
    """
    report = run_ref2va_qwen_image_test(
        prompt, prepared_images, include_states=True
    )
    hidden = report.pop("_hidden_states")
    token_tags = report.pop("_text_token_tags")
    if hidden.ndim != 2 or hidden.shape[1] != 2560:
        raise RuntimeError(
            f"Expected raw Qwen states [tokens,2560], got {tuple(hidden.shape)}."
        )
    if token_tags.shape != (hidden.shape[0],):
        raise RuntimeError("Qwen modality tags do not match hidden-state rows.")

    matrix, mean_in, std_in, mean_out, std_out, sink_out = load_projection(
        SETTINGS.clip_projection_path
    )
    try:
        # Qwen has already been closed, so use the now-free CUDA device for
        # the small ClipProj matrix multiply, then return CPU conditioning to
        # the streamed REF2VA transformer.
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        hidden = hidden.to(device=device, dtype=torch.float32).contiguous()
        matrix = matrix.to(device=device, dtype=torch.float32).contiguous()
        mean_in = mean_in.to(device=device)
        std_in = std_in.to(device=device)
        mean_out = mean_out.to(device=device)
        std_out = std_out.to(device=device)
        sink_out = sink_out.to(device=device)
        conditioning = ((hidden - mean_in) / std_in) @ matrix
        conditioning = conditioning * std_out + mean_out
        # Match the standalone H3 text encoder's learned sink-token handling.
        conditioning[0] = sink_out
        conditioning = conditioning.contiguous()
        if conditioning.shape != (hidden.shape[0], 5120):
            raise RuntimeError(
                f"Unexpected REF2VA ClipProj output: {tuple(conditioning.shape)}."
            )
        if not bool(torch.isfinite(conditioning).all().item()):
            raise RuntimeError("REF2VA ClipProj output contains NaN or Inf.")
        if not bool(torch.all((token_tags == 0) | (token_tags == 1)).item()):
            raise RuntimeError("REF2VA Qwen tags must be VIDEO=0 or TEXT=1.")
        report["clip_projection"] = "mmh3-4b-ClipProj-v3.1"
        report["conditioning_shape"] = list(conditioning.shape)
        report["conditioning_dtype"] = str(conditioning.dtype)
        report["modality_rows"] = {
            "video": int((token_tags == 0).sum().item()),
            "text": int((token_tags == 1).sum().item()),
        }
        result = conditioning.cpu().contiguous()
        report["clip_projection_device"] = str(device)
        return result, token_tags.cpu().long(), report
    finally:
        del matrix, mean_in, std_in, mean_out, std_out, sink_out
        if "hidden" in locals():
            del hidden
        if "conditioning" in locals():
            del conditioning
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
