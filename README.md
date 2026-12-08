# LowVRAM-MiniMax-H3

A standalone Flask application for MiniMax-H3 FL2VA (joint video and audio generation), targeting low-memory NVIDIA GPUs.

## Current status

The standalone Flask interface, job manager, block-level progress/cancellation, Q3_K streamed transformer core, Qwen/ClipProj text conditioning, LightVAE-Lite video decoder, and CPU-first stereo AudioVAE decoder have been ported.

**The full checkpoint run has not yet been validated in this new repository.** Generation is enabled only when all local model/toolchain prerequisites are detected; the first run performs the actual checkpoint preflight. The working ComfyUI implementation in [my-h3-tests](https://github.com/ziyaad30/my-h3-tests/tree/ComfyUI-H3) remains the behavioral reference and is not modified by this project.

## Design constraints

- The inference engine is independent of Flask and contains no ComfyUI imports.
- Preserve joint video/audio denoising and separate video/audio latent outputs.
- Keep the Q3_K GGUF checkpoint memory-mapped; do not load the complete transformer into RAM or VRAM.
- Stage one active transformer block on CUDA at a time; stream matrix weight tiles.
- Decode video with CPU-resident LightVAE-Lite weights and one active decoder block on CUDA.
- Decode stereo audio on CPU by default to avoid competing for the 4 GB GPU.
- Measure CUDA allocated/reserved peaks and streamed tile working sets.
- Do not silently change model quality, sampler behavior, or denoising evaluation count.
- Progress updates and cancellation are checked at transformer-block boundaries.
- Do not write intermediate latent or tensor debug files. Only final media files are written.

## Model files

Place the following files in the indicated paths, or set the matching environment variables:

| Purpose | Default path | Environment variable |
| --- | --- | --- |
| FL2VA transformer (Q3_K) | `models/diffusion_models/minimax_h3_fl2va_pruned-Q3_K.gguf` | `H3_MODEL_PATH` |
| Qwen text encoder GGUF | No default filename | `H3_QWEN_PATH` |
| H3 ClipProj-v3.1 | No default filename | `H3_CLIP_PROJECTION_PATH` |
| LightVAE-Lite video decoder | `models/vae/lightvae-lite-h3-decoder.safetensors` | `H3_VIDEO_VAE_PATH` |
| H3 FP32 audio decoder | `models/vae/minimax_h3_audio_vae_fp32.safetensors` | `H3_AUDIO_VAE_PATH` |

The Qwen GGUF and ClipProj filenames vary by installation, so they must be explicitly configured. The Qwen GGUF must work with the project's modified `llama-cpp-python` build exposing `llama_get_layer_output`.

Model weights are not included in this repository.

## Setup

Use the Python environment that already has a compatible CUDA-enabled PyTorch build and the modified `llama-cpp-python` package. Install the remaining dependencies without letting pip replace PyTorch:

```powershell
python -m pip install -r requirements.txt
```

Set the two text-conditioning paths, for example:

```powershell
$env:H3_QWEN_PATH = "C:\path\to\your-qwen-gguf.gguf"
$env:H3_CLIP_PROJECTION_PATH = "C:\path\to\your-clipproj.safetensors"
python app.py
```

Run the compact checkpoint/toolchain preflight first, then start the UI:\n\n```powershell\npython -m scripts.preflight\npython app.py\n```\n\nOpen http://127.0.0.1:7860. FFmpeg must be installed and available on `PATH`.

Optional settings:

- `H3_OUTPUT_DIR` — output directory (default: `output/`)
- `H3_QWEN_GPU_LAYERS` — llama.cpp GPU layer count (default: `-1`, matching the reference path)
- `H3_HOST` / `H3_PORT` — local web server binding
- `H3_DEBUG` — enable Flask debug mode (default off)

## Known reference configuration

The existing ComfyUI FL2VA implementation has a recorded successful run on a GTX 1650 4 GB GPU with 16 GB system RAM, Q3_K transformer, `res_multistep`, and 4 denoising evaluations. The recorded video latent was `[1,24,7,22,38]` and audio latent `[1,32,2,37]`. This is a reference result, not a promise that every duration or resolution will fit.

## Roadmap

1. Standalone application and diagnostics — implemented.
2. Standalone streamed transformer, Qwen conditioning, and VAE decoder ports — implemented; local parity still required.
3. Full Q3_K checkpoint preflight and one-step parity against the reference.
4. Full FL2VA sampling parity and complete video/audio MP4 output test on the GTX 1650.
5. Measure and optimize peak host RAM, CUDA memory, and elapsed time without reducing output quality.
6. Add image-to-video endpoint conditioning after text-to-video is validated.
