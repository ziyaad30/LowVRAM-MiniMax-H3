# Experimental VDN-Inspired Attention

This branch adds isolated experiments only. No existing production or test
files are edited.

## Files

- `exp_vdn_sparse_attention.py`: frame-aware native INT8 sparse route builder
  and attention wrapper.
- `exp_vdn_test_app.py`: launches the existing Q4_K test UI on port 7875 and
  monkey-patches the sparse attention function only inside that Python process.

## Routing experiment

For each video query tile, the route guarantees:
1. all non-video key tiles (text/audio context) remain selected;
2. video key tiles overlapping a local frame window remain selected;
3. first and last video-frame key tiles remain selected as global anchors;
4. the remaining budget is filled using the existing pooled Q/K top-k score.

Frame boundaries are calculated from the actual packed sequence layout. The
H3 video patchifier emits tokens in time-major, then spatial-row/column order.
For the fixed 480x480 test canvas, the VAE's 8x spatial compression followed
by 2x2 patching gives 30x30 = 900 tokens per latent video frame. The app checks
that the video token count divides evenly by this value; it refuses to guess
otherwise.

This is a research experiment, not a VDN-H3 port. It does not add a learned
DeltaNet branch or change model weights.

## Run

Open `exp_vdn_test_app.py` in PyCharm and click **Run**. The experimental
app opens at http://127.0.0.1:7875. The UI defaults to the known-good 480x480, 39-frame, 4-step setup. Width,
height, frame count and denoising steps are editable per run. Change
`WINDOW_RADIUS` near the top of the launcher only when testing a different
local temporal window.

### Optional I2V

The experimental UI accepts an optional first-frame image (PNG, JPG or WEBP,
up to 20 MB). Leave it empty for T2V. When supplied, the upload is passed to
the existing `H3Pipeline.generate(image_path=...)` first-frame conditioning
path; image encoding and keyframe conditioning are not reimplemented. The
temporary upload is deleted when the generation worker finishes. The
frame-aware attention patch remains the only model-side experiment.

The original `python test_app.py` remains unchanged and continues to use the
original routing implementation on port 7874.

## Safety / rollback

The experiment only replaces the in-memory Python function after importing the
existing app. It does not write into or alter existing source files. Stop the
experimental app and switch back to `prototype/kitchen-sparse-studio` to
return to the exact previous working branch.


## Developer workflow preference

The user runs Python scripts from the **PyCharm Run button**. Do not make
PowerShell environment-variable commands the normal run instructions. Keep
experimental settings configurable through constants near the top of the
experimental launcher, or expose them in its UI when appropriate. If a
temporary shell command is ever mentioned, clearly label it as optional;
the primary instructions must be PyCharm Run-button steps.

When adding or changing a test app, make sure its default configuration can
be launched directly from PyCharm without requiring a terminal command or
environment-variable setup.
