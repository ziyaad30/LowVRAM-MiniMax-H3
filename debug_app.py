"""Isolated H3 video-VAE encode/decode test. Does not import or modify the generation app."""
from __future__ import annotations

import gc
import threading
import types
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps
from safetensors import safe_open

from management.settings import SETTINGS
from engine.h3_native.vae import load_h3_video_vae
from engine.video_vae import _streaming_decoder_forward, _streaming_decode_pixels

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
    enc = [k for k in keys if k.startswith("encoder.")]
    dec = [k for k in keys if k.startswith("decoder.")]
    required = [
        "encoder.conv_in.weight",
        "encoder.down.0.block.1.norm1.weight",
        "encoder.down.0.block.1.conv1.weight",
        "decoder.x_embedder.weight",
        "decoder.transformer_blocks.0.attn.to_qkv.weight",
        "decoder.proj_out.weight",
    ]
    return {
        "path": str(CHECKPOINT), "exists": True, "tensor_count": len(keys),
        "encoder_tensor_count": len(enc), "decoder_tensor_count": len(dec),
        "required_keys": {k: k in keys for k in required},
        "encoder_key_examples": sorted(enc)[:12],
    }


def get_model():
    global _model
    if _model is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(f"VAE checkpoint not found: {CHECKPOINT}")
        print(f"[DEBUG VAE] Loading BOTH encoder and decoder from: {CHECKPOINT}", flush=True)
        # One checkpoint, one VAE object. Explicitly load encoder weights as well
        # as the decoder weights from this exact same safetensors file.
        model = load_h3_video_vae(
            str(CHECKPOINT), device="cpu", dtype=torch.float16,
            include_prefixes=("encoder.",),
        )
        model.decoder.forward = types.MethodType(_streaming_decoder_forward, model.decoder)
        model._decode_pixels = types.MethodType(_streaming_decode_pixels, model)
        _model = model
        print("[DEBUG VAE] Combined encoder + decoder loaded.", flush=True)
    return _model


def release_encoder(model):
    model.encoder.to(device="cpu")
    gc.collect()
    torch.cuda.empty_cache()


@app.get("/")
def index():
    report = checkpoint_report()
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 VAE Debug</title><style>
body{{font:15px Segoe UI,Arial;background:#10151d;color:#e8edf5;margin:32px;max-width:900px}}
.panel{{background:#192331;border:1px solid #344255;border-radius:12px;padding:20px;margin:16px 0}}
button{{background:#7c9cff;color:#10151d;border:0;border-radius:8px;padding:11px 18px;font-weight:700;cursor:pointer}}
input{{margin:12px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c8dc}}
img{{max-width:100%;max-height:420px}}.muted{{color:#9aabc0}}
</style></head><body><h1>MiniMax H3 · VAE diagnostic</h1>
<p class="muted">Isolated test only. It does not start or modify the FL2VA generation pipeline.</p>
<div class="panel"><h2>Checkpoint inspection</h2><pre>{report}</pre></div>
<div class="panel"><h2>Encode → Decode round-trip</h2>
<p>Loads the encoder and decoder from the same configured LightVAE safetensors file, encodes one image, then decodes that latent.</p>
<form id="test"><input type="file" name="image" accept="image/png,image/jpeg,image/webp" required>
<div><label>Test width <input name="width" type="number" value="256" min="64" max="1024" step="16"></label>
<label>Test height <input name="height" type="number" value="256" min="64" max="1024" step="16"></label></div>
<button id="run">Run VAE test</button></form><p id="status" class="muted">Waiting for an image.</p><pre id="details"></pre><img id="result" hidden></div>
<script>
document.getElementById('test').addEventListener('submit',async e=>{e.preventDefault();
const b=document.getElementById('run'),s=document.getElementById('status'),d=document.getElementById('details'),im=document.getElementById('result');
b.disabled=true;s.textContent='Encoding and decoding… check the console for block progress.';d.textContent='';im.hidden=true;
try{const r=await fetch('/api/test',{method:'POST',body:new FormData(e.target)});const j=await r.json();
if(!r.ok)throw new Error(j.error||'Test failed');s.textContent='PASS — encode and decode completed.';d.textContent=JSON.stringify(j,null,2);im.src=j.image_url+'?t='+Date.now();im.hidden=false;
}catch(x){s.textContent='FAIL';d.textContent=x.message;}finally{b.disabled=false;}});
</script></body></html>"""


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
            image = ImageOps.fit(src.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.uint8).copy()

        model = get_model()
        pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float()
        pixels = (pixels / 127.5 - 1.0).to("cuda", dtype=torch.float16)
        del array, image
        print(f"[DEBUG VAE] Encoding image {width}x{height}", flush=True)
        model.encoder.to("cuda")
        try:
            with torch.inference_mode():
                # The decoder defines model.device (CPU by design); explicitly keep
                # the image and encoder activations on CUDA during this encode test.
                x = pixels.unsqueeze(2)
                x = ((x + 1.0) * 0.5 - model.pixel_mean.to(device="cuda", dtype=x.dtype)) / model.pixel_std.to(device="cuda", dtype=x.dtype)
                moments = model._tiled_moments(x).float()
                mean = moments[:, :24]
                latent = ((mean - model.latents_mean.to(mean)) / model.latents_std.to(mean))
                latent = latent.detach().to("cpu", dtype=torch.float32).contiguous()
                del x, moments, mean
        finally:
            release_encoder(model)
            del pixels
        torch.cuda.synchronize()
        print(f"[DEBUG VAE] Encoded latent: {tuple(latent.shape)}; starting decode", flush=True)
        with torch.inference_mode():
            decoded = model.decode_to_pixels(latent)
        torch.cuda.synchronize()
        frame = decoded[0, :, 0].detach().float().cpu().clamp(-1, 1)
        rgb = ((frame.permute(1, 2, 0).numpy() + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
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
