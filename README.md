# LowVRAM-MiniMax-H3

A standalone Flask application for MiniMax-H3 FL2VA (joint video and audio generation), targeting low-memory NVIDIA GPUs.

## Current status

The standalone Flask interface, job manager, block-level progress/cancellation, Q3_K streamed transformer core, Qwen/ClipProj text conditioning, CPU-first stereo AudioVAE decoder, and an independent H3 INT8 ConvRot video-VAE decoder are implemented. The VAE loader preserves quantized weights and streams one decoder block to CUDA at a time.

**The full checkpoint run has not yet been validated in this new repository.** Generation is enabled only when all local model/toolchain prerequisites are detected; the first run performs the actual checkpoint preflight. The working ComfyUI implementation in [my-h3-tests](https://github.com/ziyaad30/my-h3-tests/tree/ComfyUI-H3) remains the behavioral reference and is not modified by this project.

## Design constraints

- The inference engine is independent of Flask and contains no ComfyUI imports. The H3 VAE uses the standalone comfy-kitchen quantized tensor runtime.
- Preserve joint video/audio denoising and separate video/audio latent outputs.
- Keep the Q3_K GGUF checkpoint memory-mapped; do not load the complete transformer into RAM or VRAM.
- Stage one active transformer block on CUDA at a time; stream matrix weight tiles.
- Keep the supplied INT8 ConvRot LightVAE checkpoint in its original quantized form; do not load its INT8 tensors as ordinary floating-point Linear weights.
- Decode stereo audio on CPU by default to avoid competing for the 4 GB GPU.
- Measure CUDA allocated/reserved peaks and streamed tile working sets.
- Do not silently change model quality, sampler behavior, or denoising evaluation count.
- Progress updates and cancellation are checked at transformer-block boundaries.
- Do not write intermediate latent or tensor debug files. Only final media files are written.

## Model files

The application uses fixed paths in `management/settings.py`, matching the local ComfyUI model directory:

| Purpose | Exact default path |
| --- | --- |
| FL2VA transformer (Q3_K) | `models\diffusion_models\minimax_h3_fl2va_pruned-Q3_K.gguf` |
| Qwen3-VL 4B text encoder | `models\text_encoders\Qwen3VL-4B-Instruct-Q4_K_M.gguf` |
| H3 ClipProj-v3.1 | `models\clip_projections\mmh3-4b-ClipProj-v3.1.safetensors` |
| LightVAE-Lite INT8 ConvRot video VAE (I2V encoder and video decoder) | `models\vae\minimax_h3_lightvae_lite_vae_int8_convrot.safetensors` |
| LightVAE-Lite INT8 ConvRot video decoder | `models\vae\minimax_h3_lightvae_lite_vae_int8_convrot.safetensors` |
| H3 FP32 audio decoder | `models\vae\minimax_h3_audio_vae_fp32.safetensors` |

Model weights are not included in this repository. The paths are defined directly in `management/settings.py`; no environment variables are required. Change those constants there only if your model folder is somewhere else.

The configured `minimax_h3_lightvae_lite_vae_int8_convrot.safetensors` is currently the shared video-VAE checkpoint for both first-frame image encoding and generated-video decoding. `H3ImageConditionEncoder` loads its encoder and quantization convolution; `H3VideoDecoder` uses its decoder. The encoder is released from GPU before sampling. INT8 ConvRot weights and row scales remain quantized; each decoder block is moved to CUDA for its forward pass and returned to CPU immediately afterwards. The pointwise post-quant convolution remains separate rather than being folded into a quantized projection. Run `python -m scripts.vae_smoke_test` to test the decoder without generating a full video.

### Qwen download

Use the official Qwen GGUF repository. For this 4 GB GPU setup, start with **Q4_K_M (about 2.5 GB)**:

- [Download Qwen3VL-4B-Instruct-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf)
- [Official model files and documentation](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF)

The GGUF model card provides separate `mmproj` files for image/vision input. This H3 text-conditioning path extracts text hidden states, so the standalone integration currently points to the language-model GGUF; do not download the vision projector unless we later add image conditioning through Qwen.

The Qwen GGUF belongs in `models\text_encoders`, matching the existing H3 ComfyUI loader. The Qwen file must be compatible with the project custom `llama-cpp-python` build exposing `llama_get_layer_output`. We still need to verify that exact Qwen3-VL GGUF against the local custom build before the first generation.


## VAE diagnostic reference: `debug_app.py`

`debug_app.py` is the known-good isolated reference for the H3 video-VAE image round-trip. Keep it independent: do not import it into the production app, do not modify it as part of FL2VA conditioning work, and do not treat a round-trip pass as proof that first-frame conditioning is correct inside the transformer.

### Checkpoint and model construction

- The checkpoint is exactly `SETTINGS.video_vae_path` (currently `minimax_h3_lightvae_lite_vae_int8_convrot.safetensors`).
- It loads the combined checkpoint on CPU with `include_prefixes=("encoder.", "quant_conv.", "decoder.", "post_quant_conv.")`.
- The loader detects the pruned LightVAE encoder block structure from checkpoint keys before assigning tensors.
- It constructs `StandaloneComfyVAE(model)` and runs the same default-node sequence as ComfyUI: `VAEEncode().encode(vae, pixels)[0]`, followed by `VAEDecode().decode(vae, {"samples": latent})[0]`.
- The encoder and quantization convolution are staged on CUDA for encoding, then returned to CPU and CUDA cache is cleared before decoding. Decoder components are staged block-by-block.

### Input preprocessing

- Accepts one uploaded PNG, JPEG, or WEBP image.
- Resizes with `scalerack.magic_kernel_sharp(..., version=2021)` using resize-to-cover, then center-crops to the requested dimensions.
- Converts the resulting RGB image to a NumPy uint8 array, then to a float32 tensor shaped `[1,H,W,3]` with values in `[0,1]`. The Comfy-compatible VAE adapter performs its own expected normalization and latent normalization.
- Width and height are constrained to 64–1024 and multiples of 16.

### Full-grid decode — important constraint

The diagnostic replaces the decoder's forward method with `_debug_full_grid_decoder_forward` and replaces `_decode_pixels` with `_debug_full_grid_decode_pixels`. This is a complete spatial-grid decode, not tiled or chunked image decoding. It stages the input projection, positional embedding, each transformer block, output norm, and output projection on CUDA as needed, moving staged modules back to CPU afterwards. Preserve this full-grid behavior; do not introduce spatial tiling or internal spatial chunks to solve memory or image-quality issues.

### What a passing test proves

A pass proves that this checkpoint and the diagnostic's preprocessing can encode one image through the Comfy-compatible VAE encode node and decode that latent through the full-grid VAE decoder. The report records the latent shape, decoded shape, input size, output path, and CUDA allocated/reserved memory.

It does **not** prove that the FL2VA transformer receives the latent in the exact expected keyframe layout, patch order, positional segment, visual-conditioning noise/timestep, or packed context position. Those are separate generation-time checks and belong in `debug_flv_app.py`. Do not change `debug_app.py` to add those checks.

## Setup

Use the existing Python environment with CUDA-enabled PyTorch and your custom `llama-cpp-python` build. Install the remaining dependencies without replacing PyTorch:

```powershell
python -m pip install -r requirements.txt
```

Place the five model files at the exact paths above, then run:

```powershell
python -m scripts.preflight
python -m scripts.vae_smoke_test
python app.py
```

Open http://127.0.0.1:7860. FFmpeg must be installed and available on `PATH`.

## Known reference configuration

The existing ComfyUI FL2VA implementation has a recorded successful run on a GTX 1650 4 GB GPU with 16 GB system RAM, Q3_K transformer, `res_multistep`, and 4 denoising evaluations. The recorded video latent was `[1,24,7,22,38]` and audio latent `[1,32,2,37]`. This is a reference result, not a promise that every duration or resolution will fit.

## Roadmap

1. Standalone application and diagnostics — implemented.
2. Standalone streamed transformer, Qwen conditioning, and FP32 AudioVAE port — implemented; local parity still required.
3. Standalone INT8 ConvRot LightVAE-Lite decoder and block streaming — implemented; local GPU smoke test and ComfyUI output parity still required.
4. Full Q3_K checkpoint preflight and one-step parity against the reference.
5. Full FL2VA sampling parity and complete video/audio MP4 output test on the GTX 1650.
6. Measure and optimize peak host RAM, CUDA memory, and elapsed time without reducing output quality.
7. Add image-to-video endpoint conditioning after text-to-video is validated.
