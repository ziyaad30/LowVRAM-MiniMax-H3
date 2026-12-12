# LowVRAM MiniMax H3 — Proto Beta

This clean branch contains the working **Proto Beta** launcher and its runtime dependency chain only.

## Start the app

From the repository root, in the configured Python environment:

```cmd
python proto_beta_app.py
```

Open the local address printed by Flask. Do not launch `test_app.py` directly: `proto_beta_app.py` imports it, configures the experimental frame-aware sparse attention, and supplies the Proto Beta UI and generation settings.

## What is included

- `proto_beta_app.py`: the sole application entry point.
- `test_app.py`: the Flask/job/UI base that Proto Beta currently extends.
- `exp_vdn_sparse_attention.py`: the active bounded frame-candidate attention router.
- `engine/` and `management/`: the engine, model, VAE, LoRA, configuration and native-kernel loader modules required by that launch path.
- `requirements.txt`, `NOTES.md`, and required third-party notices/licenses.

Old launchers, debug apps, benchmarks, unrelated Ref2VA/continuation experiments, unused UI assets, and standalone test scripts are intentionally not carried into this branch.

## Environment and models

Install the Python packages in `requirements.txt`. Install PyTorch separately for the local CUDA driver, and use the project's compatible custom `llama-cpp-python` build exposing `llama_get_layer_output`; do not replace a working build blindly.

Model paths are configured in `management/settings.py`. Model weights and generated outputs are not committed. The sparse INT8 attention loader obtains its platform binary through its pinned upstream download path when needed.

## Branch discipline

This branch is the clean working home for Proto Beta. The original experimental branches remain unchanged as historical/reference branches. When adding code, include only runtime dependencies or deliberately maintained documentation/tests.

MANY TODO's HERE
