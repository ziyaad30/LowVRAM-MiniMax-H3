"""Compare MiniMax-H3 VAE round-trips from ComfyUI and LowVRAM standalone.

Run from the LowVRAM-MiniMax-H3 repository:
  python tools/compare_comfy_vae.py --image "C:\\path\\to\\the\\same_test_image.png"

This diagnostic imports ComfyUI only in this separate script. It does not modify
app.py or the standalone engine, and writes PNG/JSON diagnostics only (no .pt files).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
import scalerack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMFY_ROOT = Path(r"C:\Users\User\PycharmProjects\pythonProject")


def prepare_image(path: Path, width: int, height: int) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    sw, sh = image.size
    scale = max(width / sw, height / sh)
    rw, rh = max(width, int(np.ceil(sw * scale))), max(height, int(np.ceil(sh * scale)))
    if (rw, rh) != image.size:
        image = scalerack.magic_kernel_sharp(image, width=rw, height=rh, version=2021)
    left, top = (rw - width) // 2, (rh - height) // 2
    return image.crop((left, top, left + width, top + height))


def tensor_image(tensor: torch.Tensor) -> Image.Image:
    """Convert [B,C,T,H,W] or [B,T,H,W,C] decoded frame to RGB PIL."""
    if tensor.ndim == 5 and tensor.shape[1] in (3, 4):
        frame = tensor[0, :, 0].detach().float().cpu().clamp(0, 1)
        arr = (frame.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    elif tensor.ndim == 5 and tensor.shape[-1] in (3, 4):
        frame = tensor[0, 0].detach().float().cpu().clamp(0, 1)
        arr = (frame.numpy() * 255).round().astype(np.uint8)
    else:
        raise RuntimeError(f"Unexpected decoded tensor shape: {tuple(tensor.shape)}")
    return Image.fromarray(arr[..., :3], "RGB")


def metrics(a: Image.Image, b: Image.Image) -> dict:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    diff = aa - bb
    mse = float(np.mean(diff * diff))
    return {
        "mae_0_255": round(float(np.mean(np.abs(diff))), 5),
        "rmse_0_255": round(float(np.sqrt(mse)), 5),
        "max_abs_0_255": round(float(np.max(np.abs(diff))), 5),
        "psnr_db": None if mse == 0 else round(float(20 * np.log10(255.0 / np.sqrt(mse))), 5),
    }


def tensor_metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    aa, bb = a.detach().float().cpu(), b.detach().float().cpu()
    result = {"shape_a": list(aa.shape), "shape_b": list(bb.shape)}
    if aa.shape != bb.shape:
        result["same_shape"] = False
        return result
    diff = aa - bb
    mse = float(torch.mean(diff.square()))
    result.update({
        "same_shape": True,
        "mae": round(float(diff.abs().mean()), 8),
        "rmse": round(float(mse ** 0.5), 8),
        "max_abs": round(float(diff.abs().max()), 8),
    })
    return result


def save_comparison(path: Path, images: list[tuple[str, Image.Image]]) -> None:
    w, h = images[0][1].size
    label_h = 34
    cols = 2
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * (h + label_h)), (24, 27, 32))
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(images):
        x, y = (index % cols) * w, (index // cols) * (h + label_h)
        draw.text((x + 8, y + 9), label, fill=(245, 245, 245))
        canvas.paste(image, (x, y + label_h))
    canvas.save(path)


def standalone_roundtrip(image: Image.Image, checkpoint: Path):
    sys.path.insert(0, str(PROJECT_ROOT))
    import debug_app
    from engine.h3_native.vae import TemporalPlan

    debug_app.CHECKPOINT = checkpoint
    model = debug_app.get_model()
    width, height = image.size
    array = np.asarray(image, dtype=np.uint8).copy()
    pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    del array
    model.encoder.to("cuda")
    model.quant_conv.to("cuda")
    try:
        with torch.inference_mode():
            x = pixels.to(device="cuda", dtype=torch.float32).div_(127.5).sub_(1.0)
            x = ((x + 1.0) * 0.5 - model.pixel_mean.to(x)) / model.pixel_std.to(x)
            x = x.to(dtype=torch.float16)
            moments = model._encode_moments(x).float()[:, :, -1:]
            mean = moments[:, :model.z_dim]
            latent = (mean - model.latents_mean.to(mean)) / model.latents_std.to(mean)
            latent_cpu = latent.detach().to("cpu", dtype=torch.float32).contiguous()
            del x, moments, mean, latent
    finally:
        debug_app.release_encoder(model)
        del pixels
    torch.cuda.synchronize()
    with torch.inference_mode():
        z = latent_cpu.to(device=model.device, dtype=model.dtype)
        z = z * model.latents_std.to(z) + model.latents_mean.to(z)
        # TemporalPlan is a codec helper, not an AutoencoderKLH3Video attribute.
        plan = TemporalPlan.of(1, model.clip_length, model.token_drop,
                               ratio_t=model.patch_size_t)
        clip = z.expand(-1, -1, plan.chunk_tokens, -1, -1).contiguous()
        raw = model._decode_pixels(clip)
        frame = raw[:, :, plan.pre_padding:plan.pre_padding + 1]
        decoded = model._finalize(frame).float().add(1).mul(0.5).clamp_(0, 1)
        result = tensor_image(decoded)
        del z, clip, raw, frame, decoded
    torch.cuda.synchronize()
    return latent_cpu, result, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--comfy-root", type=Path, default=DEFAULT_COMFY_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    args = parser.parse_args()

    # Python sets sys.path[0] to the tools/ directory when this file is run
    # as `python tools\\compare_comfy_vae.py`; add the repository root first.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from management.settings import SETTINGS
    checkpoint = Path(args.checkpoint or SETTINGS.video_vae_path).expanduser()
    if not args.comfy_root.joinpath("comfy", "sd.py").is_file():
        raise FileNotFoundError(f"ComfyUI source not found under: {args.comfy_root}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {checkpoint}")
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this comparison.")

    image = prepare_image(args.image, args.width, args.height)
    output_dir = PROJECT_ROOT / "debug_vae_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Running standalone full-grid encode/decode...", flush=True)
    standalone_latent, standalone_image, standalone_model = standalone_roundtrip(image, checkpoint)
    import debug_app
    debug_app._model = None
    del standalone_model
    gc.collect()
    torch.cuda.empty_cache()

    print("[2/3] Loading the same checkpoint through ComfyUI's actual VAE loader...", flush=True)
    sys.path.insert(0, str(args.comfy_root))
    import comfy.sd
    import comfy.utils

    state_dict, metadata = comfy.utils.load_torch_file(str(checkpoint), return_metadata=True)
    comfy_vae = comfy.sd.VAE(
        sd=state_dict,
        device=torch.device("cuda:0"),
        dtype=torch.float16,
        metadata=metadata,
    )
    del state_dict
    gc.collect()

    print("[3/3] ComfyUI encode/decode + cross-decode of standalone latent...", flush=True)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(rgb).unsqueeze(0).contiguous()
    with torch.inference_mode():
        comfy_latent = comfy_vae.encode(image_tensor)
        comfy_latent_cpu = comfy_latent.detach().to("cpu", dtype=torch.float32).contiguous()
        comfy_decoded = comfy_vae.decode(comfy_latent)
        comfy_image = tensor_image(comfy_decoded)
        cross_decoded = comfy_vae.decode(standalone_latent)
        cross_image = tensor_image(cross_decoded)
    del image_tensor, comfy_latent, comfy_decoded, cross_decoded, comfy_vae, metadata
    gc.collect()
    torch.cuda.empty_cache()

    diff = Image.fromarray(
        np.clip(np.abs(np.asarray(comfy_image, dtype=np.int16) -
                       np.asarray(standalone_image, dtype=np.int16)) * 4, 0, 255).astype(np.uint8),
        "RGB",
    )
    comparison_path = output_dir / "comfy_vs_standalone.png"
    save_comparison(comparison_path, [
        ("Input", image),
        ("ComfyUI VAE round-trip", comfy_image),
        ("Standalone VAE round-trip", standalone_image),
        ("ComfyUI decoder <- standalone latent", cross_image),
        ("Absolute difference x4 (Comfy vs standalone)", diff),
    ])

    report = {
        "checkpoint": str(checkpoint),
        "comfyui_root": str(args.comfy_root),
        "input": str(args.image),
        "size": [args.width, args.height],
        "standalone_latent_shape": list(standalone_latent.shape),
        "comfyui_latent_shape": list(comfy_latent_cpu.shape),
        "normalized_latent_difference": tensor_metrics(comfy_latent_cpu, standalone_latent),
        "comfyui_vs_standalone_roundtrip": metrics(comfy_image, standalone_image),
        "standalone_vs_comfy_decoder_on_same_latent": metrics(standalone_image, cross_image),
        "files": {
            "side_by_side": str(comparison_path),
            "comfyui_roundtrip": str(output_dir / "comfy_roundtrip.png"),
            "standalone_roundtrip": str(output_dir / "standalone_roundtrip.png"),
            "comfy_decode_standalone_latent": str(output_dir / "comfy_decode_standalone_latent.png"),
        },
    }
    comfy_image.save(output_dir / "comfy_roundtrip.png")
    standalone_image.save(output_dir / "standalone_roundtrip.png")
    cross_image.save(output_dir / "comfy_decode_standalone_latent.png")
    report_path = output_dir / "comfy_vs_standalone.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
