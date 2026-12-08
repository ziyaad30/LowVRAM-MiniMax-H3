"""Safetensors loader for the standalone MiniMax H3 VAE."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import torch
from safetensors import safe_open
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

@dataclass(frozen=True)
class Signature:
    name: str
    keys: tuple[str, ...] = ()

class Header:
    def __init__(self, path, shapes, metadata):
        self.path, self.shapes, self.metadata = str(path), shapes, metadata or {}
    def require(self, signature):
        missing = [k for k in signature.keys if k not in self.shapes]
        if missing: raise ValueError(f"{self.path} is not {signature.name}; missing {missing[:4]}")
    def identifies(self, signature):
        return bool(signature.keys) and all(k in self.shapes for k in signature.keys)
    def block_count(self, prefix):
        ids = [int(k[len(prefix):].split(".",1)[0]) for k in self.shapes
               if k.startswith(prefix) and k[len(prefix):].split(".",1)[0].isdigit()]
        return max(ids)+1 if ids else 0
    def metadata_json(self, section):
        try:
            value = json.loads(self.metadata.get(section, "{}"))
            return value if isinstance(value, dict) else {}
        except (TypeError, ValueError):
            return {}

def read_header(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        return Header(path, shapes, f.metadata() or {})

def _marker(tensor):
    return json.loads(bytes(tensor.detach().cpu().to(torch.uint8).tolist()).decode("utf-8"))

def load_codec(vae_path, device, *, what, construct: Callable, dtype=None,
               signature=None, key_map=None, state_map=None):
    path = Path(vae_path)
    header = read_header(path)
    if signature is not None: header.require(signature)
    with torch.device("meta"):
        model = construct(header)
    selected = set()
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("decoder.") or key.startswith("post_quant_conv.") or key in {"latents_mean","latents_std"}:
                selected.add(key)
        state = {key: f.get_tensor(key) for key in selected}
    if state_map is not None: state = state_map(state, model)
    markers, scales = {}, {}
    for key, tensor in state.items():
        if key.endswith(".comfy_quant"): markers[key[:-len(".comfy_quant")]] = _marker(tensor)
        elif key.endswith(".weight_scale"): scales[key[:-len(".weight_scale")]] = tensor
    quantized_keys, nonquantized = set(), {}
    convrot_count = 0
    for key, tensor in state.items():
        if key.endswith(".comfy_quant") or key.endswith(".weight_scale"): continue
        if key.endswith(".weight") and tensor.dtype == torch.int8:
            module_path = key[:-len(".weight")]
            module = model.get_submodule(module_path)
            if not hasattr(module, "load_quantized"):
                raise RuntimeError(f"{key} is INT8 but {module_path} is not a quantized Linear")
            scale = scales.pop(module_path, None)
            if scale is None: raise RuntimeError(f"{key} has no matching .weight_scale tensor")
            profile = markers.get(module_path)
            if not profile or not profile.get("convrot", False):
                raise RuntimeError(f"{key} is missing its explicit ConvRot quantization profile.")
            convrot_count += 1
            params = TensorWiseINT8Layout.Params(
                scale=scale, orig_dtype=dtype or torch.float16,
                orig_shape=tuple(tensor.shape), is_weight=True,
                convrot=True, convrot_groupsize=int(profile.get("convrot_groupsize", 256)))
            module.load_quantized(QuantizedTensor(tensor, "TensorWiseINT8Layout", params))
            quantized_keys.add(key)
        else:
            if tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype or torch.float16)
                # Replace the source tensor immediately. Keeping every FP32 source
                # alive until the whole checkpoint is converted doubles the host-RAM
                # peak during VAE loading.
                state[key] = tensor
            nonquantized[key] = tensor
    if scales: raise RuntimeError(f"orphan INT8 scales: {list(scales)[:4]}")
    if not convrot_count: raise RuntimeError("No ConvRot profiles were found in the INT8 VAE.")
    incompatible = model.load_state_dict(nonquantized, strict=False, assign=True)
    allowed_missing = set(quantized_keys) | {
        "decoder.mask_token", "post_quant_conv.weight", "post_quant_conv.bias",
        "latents_mean", "latents_std"}
    missing_decoder = [k for k in incompatible.missing_keys
                       if k.startswith("decoder.") and k not in allowed_missing]
    if missing_decoder: raise RuntimeError(f"{what} is missing decoder weights: {missing_decoder[:6]}")
    if incompatible.unexpected_keys:
        raise RuntimeError(f"{what} has unexpected decoder tensors: {incompatible.unexpected_keys[:6]}")
    from .vae import LATENTS_MEAN, LATENTS_STD, PIXEL_MEAN, PIXEL_STD, ROPE_THETA, VIDEO_ROPE_DIM_RATIO
    model.pixel_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(1,3,1,1,1)
    model.pixel_std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(1,3,1,1,1)
    if model.latents_mean.is_meta: model.latents_mean = torch.tensor(LATENTS_MEAN).view(1,-1,1,1,1)
    if model.latents_std.is_meta: model.latents_std = torch.tensor(LATENTS_STD).view(1,-1,1,1,1)
    dim = int(64 * VIDEO_ROPE_DIM_RATIO)
    model.decoder.pos_embed.inv_freq = 1 / ROPE_THETA ** torch.arange(0,1,2*3/dim,dtype=torch.float32)
    if model.decoder.mask_token.is_meta:
        model.decoder.mask_token = torch.zeros(1,1,model.decoder.register_tokens.shape[-1])
    if model.post_quant_conv.weight.is_meta:
        model.post_quant_conv.weight = torch.nn.Parameter(
            torch.eye(24,dtype=torch.float16).view(24,24,1,1,1), requires_grad=False)
    if model.post_quant_conv.bias is not None and model.post_quant_conv.bias.is_meta:
        model.post_quant_conv.bias = torch.nn.Parameter(torch.zeros(24,dtype=torch.float16),requires_grad=False)
    unloaded = [n for n,p in model.decoder.named_parameters() if p.is_meta]
    if unloaded: raise RuntimeError(f"{what} left decoder parameters unloaded: {unloaded[:6]}")
    model.eval().requires_grad_(False)
    del state, nonquantized
    return model
