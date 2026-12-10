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

From the repository root, after switching to this branch:

```powershell
python exp_vdn_test_app.py
```

Open http://127.0.0.1:7875. The experimental app defaults to **one denoising
step** so the first test takes roughly one transformer pass rather than a
full multi-step generation. Set `EXP_VDN_STEPS=4` for a four-step comparison.

Optional local-window radius (in latent video frames; default 1):

```powershell
$env:EXP_VDN_WINDOW_RADIUS = "2"
$env:EXP_VDN_STEPS = "4"
python exp_vdn_test_app.py
```

The original `python test_app.py` remains unchanged and continues to use the
original routing implementation on port 7874.

## Safety / rollback

The experiment only replaces the in-memory Python function after importing the
existing app. It does not write into or alter existing source files. Stop the
experimental app and switch back to `prototype/kitchen-sparse-studio` to
return to the exact previous working branch.
