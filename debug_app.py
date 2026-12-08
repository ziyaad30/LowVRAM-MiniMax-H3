"""Isolated H3 video-VAE encode/decode test. Does not import or modify the generation app."""
from __future__ import annotations

import gc
import html
import threading
import types
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
import scalerack
from safetensors import safe_open

from management.settings import SETTINGS
from engine.h3_native.vae import load_h3_video_vae, TemporalPlan, token_ids, unpatch_rows
from engine.h3_native.dynamo import mark_token_axis

def _debug_full_grid_decoder_forward(self, x, full_dims=None, offset=None):
    """Canonical H3 decoder forward, staging weights block-by-block for low VRAM.

    This path processes the complete latent grid in one decoder pass.
    """
    batch, _, frames, height, width = x.shape
    device = torch.device("cuda:0")
    x = x.to(device=device, dtype=next(self.x_embedder.parameters()).dtype)

    self.x_embedder.to(device)
    try:
        hidden = self.x_embedder(x.flatten(2).transpose(1, 2))
    finally:
        self.x_embedder.to("cpu")
    num_patches = hidden.shape[1]

    registers = self.register_tokens.to(device=device, dtype=hidden.dtype).expand(batch, -1, -1)
    hidden = torch.cat([hidden, registers, torch.zeros_like(hidden[:, 0:1, :])], dim=1)
    del registers

    axes = self.pos_embed.axes
    dims = (frames, height, width)[-axes:]
    rope_full_dims = None if full_dims is None else tuple(full_dims[-axes:])
    rope_offset = None if offset is None else tuple(offset[-axes:])
    ids = token_ids(dims, device, torch.float32,
                    full_dims=rope_full_dims, offset=rope_offset)
    suffix = torch.zeros(1 + self.num_register_tokens, axes, device=device, dtype=ids.dtype)
    self.pos_embed.to(device)
    try:
        rope = self.pos_embed(torch.cat([ids, suffix], dim=0))
    finally:
        self.pos_embed.to("cpu")
    del ids, suffix

    mark_token_axis(hidden, dim=1)
    mark_token_axis(*rope, dim=-2)

    total = len(self.transformer_blocks)
    for index, block in enumerate(self.transformer_blocks):
        print(f"\\r[H3 VAE] Full-grid decoder block {index + 1}/{total}", end="", flush=True)
        block.to(device)
        try:
            hidden = block(hidden, rope)
        finally:
            block.to("cpu")
    print(flush=True)
    del rope

    self.norm_out.to(device)
    try:
        hidden = self.norm_out(hidden)
    finally:
        self.norm_out.to("cpu")
    self.proj_out.to(device)
    try:
        rows = self.proj_out(hidden)[:, :num_patches]
    finally:
        self.proj_out.to("cpu")
    del hidden
    return unpatch_rows(rows, frames, height, width, self.out_channels,
                        self.patch_size_t, self.patch_size)


def _debug_full_grid_decode_pixels(self, z, full_dims=None, offset=None):
    device = torch.device("cuda:0")
    self.post_quant_conv.to(device)
    try:
        projected = self.post_quant_conv(z.to(device=device, dtype=self.dtype))
    finally:
        self.post_quant_conv.to("cpu")
    return self.decoder(projected, full_dims=full_dims, offset=offset)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "debug_vae_output"
CHECKPOINT = SETTINGS.video_vae_path
app = Flask(__name__)
_lock = threading.Lock()
_model = None


def checkpoint_report():
    if not CHECKPOINT.is_file():
        return {"path": str(CHECKPOINT), "exists": False}

    with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as f:
        keys = set(f.keys())

    enc = [key for key in keys if key.startswith("encoder.")]
    dec = [key for key in keys if key.startswith("decoder.")]

    # Match ComfyUI: conv1.weight marks a retained full ResnetBlock3D.
    # A block without it is intentionally constructed as ResnetShortcut3D.
    kept_blocks = sorted(
        (int(parts[2]), int(parts[4]))
        for key in enc
        if key.endswith(".conv1.weight")
        for parts in [key.split(".")]
        if len(parts) == 7 and parts[1] == "down" and parts[3] == "block"
    )
    expected_blocks = [(level, block) for level in range(6) for block in range(2)]
    pruned_blocks = [block for block in expected_blocks if block not in kept_blocks]

    required = [
        "encoder.conv_in.weight",
        "encoder.conv_out.weight",
        "encoder.norm_out.weight",
        "decoder.x_embedder.weight",
        "decoder.transformer_blocks.0.attn.to_qkv.weight",
        "decoder.proj_out.weight",
    ]
    missing_required = [key for key in required if key not in keys]

    return {
        "path": str(CHECKPOINT),
        "exists": True,
        "tensor_count": len(keys),
        "encoder_tensor_count": len(enc),
        "decoder_tensor_count": len(dec),
        "required_base_keys": {key: key in keys for key in required},
        "missing_required_base_keys": missing_required,
        "encoder_kept_full_blocks": kept_blocks,
        "encoder_pruned_to_shortcut_blocks": pruned_blocks,
        "encoder_key_examples": sorted(enc)[:16],
        "comfyui_architecture_match": not missing_required,
    }


def get_model():
    global _model
    if _model is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(f"VAE checkpoint not found: {CHECKPOINT}")
        print(f"[DEBUG VAE] Loading BOTH encoder and decoder from: {CHECKPOINT}", flush=True)
        # Use the same whole-checkpoint load path as ComfyUI. The VAE
        # constructor detects LightVAE Lite's pruned encoder blocks from keys
        # before the loader validates and assigns the checkpoint tensors.
        model = load_h3_video_vae(
            str(CHECKPOINT), device="cpu", dtype=torch.float16,
            include_prefixes=("encoder.", "quant_conv.", "decoder.", "post_quant_conv."),
        )
        model.decoder.forward = types.MethodType(_debug_full_grid_decoder_forward, model.decoder)
        model._decode_pixels = types.MethodType(_debug_full_grid_decode_pixels, model)
        _model = model
        print("[DEBUG VAE] Combined encoder + decoder loaded.", flush=True)
    return _model


def release_encoder(model):
    model.encoder.to(device="cpu")
    model.quant_conv.to(device="cpu")
    gc.collect()
    torch.cuda.empty_cache()


@app.get("/")
def index():
    report = html.escape(str(checkpoint_report()))
    page = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 VAE Debug</title>
<style>
body { font:15px Segoe UI,Arial; background:#10151d; color:#e8edf5; margin:32px; max-width:900px }
.panel { background:#192331; border:1px solid #344255; border-radius:12px; padding:20px; margin:16px 0 }
button { background:#7c9cff; color:#10151d; border:0; border-radius:8px; padding:11px 18px; font-weight:700; cursor:pointer }
button:disabled { opacity:.5; cursor:wait }
input { margin:12px 0 }
pre { white-space:pre-wrap; overflow-wrap:anywhere; color:#b9c8dc }
img { max-width:100%; max-height:420px }
.muted { color:#9aabc0 }
</style>
</head>
<body>
<h1>MiniMax H3 · VAE diagnostic</h1>
<p class="muted">Isolated test only. It does not start or modify the FL2VA generation pipeline.</p>
<div class="panel">
<h2>Checkpoint inspection</h2>
<pre>__CHECKPOINT_REPORT__</pre>
</div>
<div class="panel">
<h2>Encode → Decode round-trip</h2>
<p>Loads the encoder and decoder from the same configured VAE safetensors file, encodes one image, then decodes that latent.</p>
<form id="test">
<input type="file" name="image" accept="image/png,image/jpeg,image/webp" required>
<div>
<label>Test width <input name="width" type="number" value="256" min="64" max="1024" step="16"></label>
<label>Test height <input name="height" type="number" value="256" min="64" max="1024" step="16"></label>
</div>
<button id="run" type="submit">Run VAE test</button>
</form>
<p id="status" class="muted">Waiting for an image.</p>
<pre id="details"></pre>
<img id="result" alt="VAE round-trip result" hidden>
</div>
<script>
const form = document.getElementById('test');
form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const button = document.getElementById('run');
    const status = document.getElementById('status');
    const details = document.getElementById('details');
    const result = document.getElementById('result');
    button.disabled = true;
    status.textContent = 'Encoding and decoding… check the console for progress.';
    details.textContent = '';
    result.hidden = true;
    try {
        const response = await fetch('/api/test', {
            method: 'POST',
            body: new FormData(form)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Test failed');
        status.textContent = 'PASS — encode and decode completed.';
        details.textContent = JSON.stringify(data, null, 2);
        result.src = data.image_url + '?t=' + Date.now();
        result.hidden = false;
    } catch (error) {
        status.textContent = 'FAIL';
        details.textContent = error.message;
    } finally {
        button.disabled = false;
    }
});
</script>
</body>
</html>"""
    return page.replace("__CHECKPOINT_REPORT__", report)


@app.post("/api/test")
def run_test():
    if not _lock.acquire(blocking=False):
        return jsonify({"error": "A VAE test is already running."}), 409
    try:
        if "image" not in request.files:
            return jsonify({"error": "Select a reference image."}), 400
        width, height = int(request.form.get("width", 256)), int(request.form.get("height", 256))
        if min(width, height) < 64 or width > 1024 or height > 1024 or width % 16 or height % 16:
            return jsonify({"error": "Width and height must be 64–1024 and divisible by 16."}), 400
        upload = request.files["image"]
        with Image.open(upload.stream) as src:
            source = src.convert("RGB")
            source_width, source_height = source.size

            # Match the LTX-2.3 I2V reference-image preprocessing:
            # Magic Kernel Sharp 2021 resize-to-cover, then centered crop.
            scale = max(width / source_width, height / source_height)
            resized_width = max(width, int(np.ceil(source_width * scale)))
            resized_height = max(height, int(np.ceil(source_height * scale)))
            if (resized_width, resized_height) != source.size:
                source = scalerack.magic_kernel_sharp(
                    source,
                    width=resized_width,
                    height=resized_height,
                    version=2021,
                )
            left = (resized_width - width) // 2
            top = (resized_height - height) // 2
            image = source.crop((left, top, left + width, top + height))
            array = np.asarray(image, dtype=np.uint8).copy()

        model = get_model()
        # Single-image diagnostic: encode the complete image grid in one pass.
        print(
            f"[DEBUG VAE] Direct full-image encode/decode: {width}x{height}; "
            f"decoder_rope_axes={model.decoder.pos_embed.axes}",
            flush=True,
        )
        # Faithful single-image path from ComfyUI MiniMaxH3VideoVAE, without
        # spatial tiling: normalize pixels, call encoder directly, keep final
        # temporal posterior cell, then decode a repeated latent clip and retain
        # its first real frame.
        pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        del array, image
        print(f"[DEBUG VAE] Encoding ONE image {width}x{height} (no tiling)", flush=True)
        model.encoder.to("cuda")
        model.quant_conv.to("cuda")
        try:
            with torch.inference_mode():
                x = pixels.to(device="cuda", dtype=torch.float32).div_(127.5).sub_(1.0)
                x = ((x + 1.0) * 0.5 - model.pixel_mean.to(x)) / model.pixel_std.to(x)
                x = x.to(dtype=torch.float16)
                # Same one-frame encoder operation, calling encoder + quant_conv
                # directly so the spatial tiling helper cannot execute.
                moments = model._encode_moments(x).float()[:, :, -1:]
                mean = moments[:, :model.z_dim]
                latent = ((mean - model.latents_mean.to(mean)) / model.latents_std.to(mean))
                latent = latent.detach().to("cpu", dtype=torch.float32).contiguous()
                del x, moments, mean
        finally:
            release_encoder(model)
            del pixels
        torch.cuda.synchronize()
        print(f"[DEBUG VAE] Encoded latent: {tuple(latent.shape)}; starting decode", flush=True)

        # Canonical one-token decode, but call the decoder on the complete
        # latent grid directly in one decoder pass.
        with torch.inference_mode():
            z = latent.to(device=model.device, dtype=model.dtype)
            z = z * model.latents_std.to(z) + model.latents_mean.to(z)
            plan = TemporalPlan.of(
                z.shape[2], model.clip_length, model.token_drop,
                ratio_t=model.patch_size_t,
            )
            # Match ComfyUI's still-latent temporal padding exactly.
            # _decode_temporal_chunks(1) pads a one-token latent by six tokens:
            # the decoder receives seven copies, not merely tokens_chunk_size (5).
            # It then drops frame_pre_padding (3) and retains the first real frame.
            clip = z.expand(-1, -1, z.shape[2] + plan.pad_tokens, -1, -1)
            # NO SPATIAL TILING: run the decoder once over the complete latent
            # grid. Only temporal padding is applied, matching ComfyUI.
            # This diagnostic explicitly disables spatial tiling. Decode the
            # complete latent grid in one pass; only temporal warm-up frames are
            # discarded. The custom decoder stages transformer blocks to CUDA.
            raw = model._decode_pixels(clip)
            frame_raw = raw[:, :, plan.pre_padding:plan.pre_padding + 1]
            decoded = model._finalize(frame_raw).float()
            del z, clip, raw, frame_raw
            decoded = ((decoded + 1.0) * 0.5).clamp_(0.0, 1.0)
        torch.cuda.synchronize()
        frame = decoded[0, :, 0].detach().cpu()
        rgb = (frame.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        OUT.mkdir(parents=True, exist_ok=True)
        target = OUT / "vae_roundtrip.png"
        Image.fromarray(rgb, "RGB").save(target)
        result = {
            "checkpoint": str(CHECKPOINT),
            "latent_shape": list(latent.shape),
            "decoded_shape": list(decoded.shape),
            "input_size": [width, height],
            "output_file": str(target),
            "gpu_allocated_mb": round(torch.cuda.memory_allocated() / 1048576, 1),
            "gpu_reserved_mb": round(torch.cuda.memory_reserved() / 1048576, 1),
        }
        del latent, decoded, frame, rgb
        gc.collect()
        torch.cuda.empty_cache()
        return jsonify({**result, "image_url": "/result/vae_roundtrip.png"})
    except Exception as exc:
        print(f"[DEBUG VAE] FAILED: {type(exc).__name__}: {exc}", flush=True)
        return jsonify({"error": f"{type(exc).__name__}: {exc}",
                        "checkpoint_report": checkpoint_report()}), 500
    finally:
        _lock.release()


@app.get("/result/<path:name>")
def result_file(name):
    return send_from_directory(OUT, name)


if __name__ == "__main__":
    print(f"[DEBUG VAE] Checkpoint: {CHECKPOINT}", flush=True)
    print("[DEBUG VAE] Open http://127.0.0.1:7861", flush=True)
    app.run(host="127.0.0.1", port=7861, debug=False, threaded=True)
