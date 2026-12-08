# LowVRAM-MiniMax-H3

A standalone Flask application for MiniMax-H3 FL2VA (joint video and audio generation), targeting low-memory NVIDIA GPUs.

## Current status

The standalone Flask interface, job manager, block-level progress/cancellation, Q3_K streamed transformer core, Qwen/ClipProj text conditioning, and CPU-first stereo AudioVAE decoder have been ported. The exact INT8 ConvRot video VAE checkpoint is configured, but its matching standalone decoder path is not ported yet.

**The full checkpoint run has not yet been validated in this new repository.** Generation is enabled only when all local model/toolchain prerequisites are detected; the first run performs the actual checkpoint preflight. The working ComfyUI implementation in [my-h3-tests](https://github.com/ziyaad30/my-h3-tests/tree/ComfyUI-H3) remains the behavioral reference and is not modified by this project.

## Design constraints

- The inference engine is independent of Flask and contains no ComfyUI imports.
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
| LightVAE-Lite INT8 ConvRot video decoder | `models\vae\minimax_h3_lightvae_lite_vae_int8_convrot.safetensors` |
| H3 FP32 audio decoder | `models\vae\minimax_h3_audio_vae_fp32.safetensors` |

Model weights are not included in this repository. The paths are defined directly in `management/settings.py`; no environment variables are required. Change those constants there only if your model folder is somewhere else.

**Video VAE compatibility note:** the configured `minimax_h3_lightvae_lite_vae_int8_convrot.safetensors` is the combined H3 LightVAE-Lite INT8 ConvRot checkpoint (about 1.04 GB). Its tensors use the newer `decoder.x_embedder` / `decoder.transformer_blocks.*.attn.to_qkv` layout with INT8 weights, row scales, and ComfyUI quantization metadata. The earlier standalone LightVAE port in this repository expects a different FP16 decoder checkpoint layout. The preflight now detects this difference and deliberately blocks generation until the matching INT8 ConvRot decoder is implemented. Merely changing the filename/path would not make the old loader compatible.

### Qwen download

Use the official Qwen GGUF repository. For this 4 GB GPU setup, start with **Q4_K_M (about 2.5 GB)**:

- [Download Qwen3VL-4B-Instruct-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf)
- [Official model files and documentation](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF)

The GGUF model card provides separate `mmproj` files for image/vision input. This H3 text-conditioning path extracts text hidden states, so the standalone integration currently points to the language-model GGUF; do not download the vision projector unless we later add image conditioning through Qwen.

The Qwen GGUF belongs in `models\text_encoders`, matching the existing H3 ComfyUI loader. The Qwen file must be compatible with the project custom `llama-cpp-python` build exposing `llama_get_layer_output`. We still need to verify that exact Qwen3-VL GGUF against the local custom build before the first generation.

## Setup

Use the existing Python environment with CUDA-enabled PyTorch and your custom `llama-cpp-python` build. Install the remaining dependencies without replacing PyTorch:

```powershell
python -m pip install -r requirements.txt
```

Place the five model files at the exact paths above, then run:

```powershell
python -m scripts.preflight
python app.py
```

Open http://127.0.0.1:7860. FFmpeg must be installed and available on `PATH`.

## Known reference configuration

The existing ComfyUI FL2VA implementation has a recorded successful run on a GTX 1650 4 GB GPU with 16 GB system RAM, Q3_K transformer, `res_multistep`, and 4 denoising evaluations. The recorded video latent was `[1,24,7,22,38]` and audio latent `[1,32,2,37]`. This is a reference result, not a promise that every duration or resolution will fit.

## Roadmap

1. Standalone application and diagnostics — implemented.
2. Standalone streamed transformer, Qwen conditioning, and FP32 AudioVAE port — implemented; local parity still required.
3. Port the actual INT8 ConvRot LightVAE-Lite decoder and verify parity against the reference.
4. Full Q3_K checkpoint preflight and one-step parity against the reference.
5. Full FL2VA sampling parity and complete video/audio MP4 output test on the GTX 1650.
6. Measure and optimize peak host RAM, CUDA memory, and elapsed time without reducing output quality.
7. Add image-to-video endpoint conditioning after text-to-video is validated.
