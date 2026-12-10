"""Launch the isolated VDN-inspired frame-aware attention experiment.

Run from the repository root:
    python exp_vdn_test_app.py

Uses the existing test UI and pipeline without editing them. Only the sparse
attention function is replaced in this process before the UI starts.
"""
from __future__ import annotations

import os

import test_app
import engine.h3_sparse_native.attention as attention
from exp_vdn_sparse_attention import sparse_video_attention, smoke_test

WINDOW_RADIUS = int(os.environ.get("EXP_VDN_WINDOW_RADIUS", "1"))
EXPERIMENT_STEPS = int(os.environ.get("EXP_VDN_STEPS", "1"))
if WINDOW_RADIUS < 0:
    raise ValueError("EXP_VDN_WINDOW_RADIUS must be non-negative.")
if EXPERIMENT_STEPS < 1:
    raise ValueError("EXP_VDN_STEPS must be at least 1.")

# Default to one denoising step so the first route/performance check is short.
# Set EXP_VDN_STEPS=4 for a full comparison after the one-step run looks sound.
test_app.STEPS = EXPERIMENT_STEPS

# H3 video patch tokens: VAE spatial compression 8x, followed by 2x2 patches.
# The test app's fixed canvas is read from its own constants, not duplicated.
if test_app.WIDTH % 16 or test_app.HEIGHT % 16:
    raise RuntimeError("Experimental frame routing requires dimensions divisible by 16.")
TOKENS_PER_FRAME = (test_app.WIDTH // 16) * (test_app.HEIGHT // 16)


def _experimental_attention(q, k, v, *, video_start, video_budget):
    return sparse_video_attention(
        q, k, v, video_start=video_start, video_budget=video_budget,
        tokens_per_frame=TOKENS_PER_FRAME, window_radius=WINDOW_RADIUS,
    )


def _experimental_smoke_test():
    result = smoke_test(
        tokens_per_frame=TOKENS_PER_FRAME,
        frames=4, budget=0.5, window_radius=WINDOW_RADIUS,
    )
    print(
        "[EXP VDN] Frame-aware routing preflight PASS | "
        f"tokens_per_frame={TOKENS_PER_FRAME} | window_radius={WINDOW_RADIUS}",
        flush=True,
    )
    return result


attention.sparse_video_attention = _experimental_attention
test_app.smoke_test = _experimental_smoke_test

_original_run_test = test_app._run_test


def _run_test_with_experimental_report(*args, **kwargs):
    _original_run_test(*args, **kwargs)
    with test_app._lock:
        report = test_app._state.get("result")
        if isinstance(report, dict):
            report.setdefault("attention", {})["backend"] = "EXP frame-aware INT8 sparse (local window + endpoint anchors + pooled top-k)"
            report["attention"]["window_radius_latent_frames"] = WINDOW_RADIUS
            report["attention"]["tokens_per_frame"] = TOKENS_PER_FRAME
            test_app._state["stage"] = f"Experimental {EXPERIMENT_STEPS}-step route test completed"


test_app._run_test = _run_test_with_experimental_report
test_app.PAGE = test_app.PAGE.replace(
    "MiniMax H3 · Q4_K Fixed Sparse Test",
    "MiniMax H3 · EXPERIMENTAL Frame-Aware Sparse Test",
).replace(
    "H3 · Fixed Sparse Q4_K Test",
    "H3 · EXPERIMENTAL Frame-Aware Q4_K Test",
).replace(
    "39 frames · 4 Euler steps",
    f"39 frames · {EXPERIMENT_STEPS} Euler steps",
).replace(
    "Euler · 4 steps",
    f"Euler · {EXPERIMENT_STEPS} steps",
)
test_app.PORT = 7875

if __name__ == "__main__":
    print(
        "[EXP VDN] Experimental app: http://127.0.0.1:7875 | "
        f"window_radius={WINDOW_RADIUS} | steps={EXPERIMENT_STEPS} | tokens_per_frame={TOKENS_PER_FRAME}",
        flush=True,
    )
    test_app.app.run(host="127.0.0.1", port=test_app.PORT, debug=False, threaded=True)
