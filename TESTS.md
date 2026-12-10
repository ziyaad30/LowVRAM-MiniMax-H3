# H3 Test & Experiment Log

Branch: `prototype/kitchen-sparse-studio`  
Repository: `ziyaad30/LowVRAM-MiniMax-H3`

This file is the running record of experiments, measured results, code changes, and tests that have **not** been run. Update it when a test is prepared, started, completed, or invalidated. Never mark a proposed experiment as tested.

## Test environment

- GPU: NVIDIA GeForce GTX 1650, 4 GB VRAM (SM75)
- System RAM: 16 GB
- Python 3.12.12 / PyTorch 2.9.0+cu126 / Triton 3.2.0
- Checkpoint under test: MiniMax-H3 Q4_K
- Main experiment app: `test_app.py` (port 7874)
- Working generation app: `debug_q4k_sampler_app.py` (port 7873); keep untouched during profiling experiments.

## Confirmed baseline

**Configuration:** T2V / FL2VA, 480×480, 39 frames, 24 FPS, 4 Euler steps, Q4_K, Kitchen INT8 sparse attention, fixed budget 30% for all steps. Transformer profiling enabled.

| Step | Attention | MLP | Block forward |
|---|---:|---:|---:|
| 1 | 48.19 s | 51.34 s | 105.10 s |
| 2 | 48.32 s | 51.78 s | 105.42 s |
| 3 | 48.95 s | 51.60 s | 106.02 s |
| 4 | 48.17 s | 51.50 s | 105.02 s |
| **Average** | **48.41 s** | **51.56 s** | **105.39 s** |

Other reported averages: LoRA loading about 3.09 s per step; block staging and offload negligible. Attention and MLP together account for nearly all measured block-forward time.

**Important profiling scope:** the current `attention` timer is a broad attention-branch timer. It includes QKV projection, normalization/RoPE, Kitchen attention, output projection, and residual work. The `mlp` timer includes FC1, SwiGLU, FC2, and residual work. These are not isolated kernel timings.

## Latest completed baseline — 2026-12-10

User-provided repeat run, same reported test setup (480×480, 39 frames, 4 Euler steps, 50 blocks, fixed sparse budget 30%):

| Step | Attention | MLP | 50-block forward |
|---|---:|---:|---:|
| 1 | 47.96 s | 51.77 s | 105.17 s |
| 2 | 49.05 s | 53.62 s | 107.98 s |
| 3 | 48.94 s | 53.61 s | 107.93 s |
| 4 | 48.25 s | 52.28 s | 105.94 s |
| **Average** | **48.55 s** | **52.82 s** | **106.76 s** |

Compared with the prior recorded baseline, this run averaged about 0.14 s more attention, 1.26 s more MLP, and 1.37 s more 50-block forward time per step. This is ordinary run-to-run variation until repeated controlled runs establish otherwise. It does not identify the internal projection/kernel split.

## Completed code changes

- **2026-12-10 — Commit `1014fda1797579c46d25f6e9bd751f452d86832f`:** updated `test_app.py` to capture `[H3 PROFILE]` output, show it in the UI during the run, and provide a Copy Profile button. Profiler lines are filtered from stdout. Verified by fetching the committed file from GitHub.
- **2026-12-10 — Commit `5dbaffd16b421ebece16620a8186118487a226ea`:** silenced frequent Werkzeug access/polling lines in the test app console.
- **2026-12-10 — Commit `1b341cf9bfa11bf647734f885bee25b7b267a0ed`:** enabled `profile_transformer=True` in `test_app.py`.
- **2026-12-10 — Commit `29e23fe68ab6a5339acf3e3c1dfe056e5b9fa6f2`:** removed the profiling flag from `debug_q4k_sampler_app.py`; the working generation app must remain free of test-only profiling changes.

## Experiments not yet run

### Isolated projection timing instrumentation — USER TEST COMPLETED (2026-12-10)

- Added per-step aggregate timing for QKV projection, attention output projection, MLP FC1, and MLP FC2 across all 50 blocks.
- Timers wrap each streamed linear call and synchronize CUDA before/after only when profiling is enabled. The timing measures the complete `TiledGGUFLinear` call, including tile decode and matmul; it does not yet split decode from matmul.
- These projection subtotals are included within the existing attention/MLP totals; do not add them to the broad totals.
- User ran the instrumented build and supplied four per-step aggregate projection lines (50 transformer blocks per step).

| Step | QKV projection | Attention output projection | MLP FC1 | MLP FC2 |
|---|---:|---:|---:|---:|
| 1 | 20.78 s | 9.35 s | 27.71 s | 11.99 s |
| 2 | 20.88 s | 9.42 s | 28.45 s | 11.83 s |
| 3 | 21.17 s | 9.42 s | 28.45 s | 11.87 s |
| 4 | 21.35 s | 9.34 s | 28.89 s | 11.67 s |
| **Average** | **21.05 s** | **9.38 s** | **28.38 s** | **11.84 s** |

- These are aggregate wall-clock timings across all 50 blocks in each step, and each projection timer wraps the full `TiledGGUFLinear` call (tile read/decode plus matrix multiplication).
- The projection subtotals are included within the existing attention/MLP totals; do not add them to the broad totals.
- In this run, FC1 is the largest measured projection, followed by QKV. This points to projection execution as a major cost, but does not yet distinguish weight decoding from matmul.
- No row-tile size change or projection kernel optimization has been tested. The supplied timing data is observational, not evidence that larger tiles will help.

### Profile detail UI capture — CODE PUSHED, AWAITING USER VERIFICATION

- Commit `3cfce92` added a dedicated `profile_detail_summary` state and a separate `PROJECTION PROFILE DETAIL` panel in `test_app.py`.
- Commit `d140a90` updated Copy Profile to include both broad profile lines and projection detail lines.
- The capture now explicitly checks `[H3 PROFILE DETAIL]` before the broader `[H3 PROFILE]` prefix. The earlier generic prefix check should also have matched the detail marker; why the user's earlier UI did not show it is not established. The explicit separate panel removes ambiguity.
- GitHub content was fetched back and checked for the detail state, panel, and capture branch. Browser/runtime verification on the user's PC is still pending.


### Projection row-tile sweep — proposed, NOT TESTED

Hypothesis: larger Q4_K projection row tiles (512 and 1024 versus the current CUDA minimum/default of 256) might reduce per-tile loop and launch overhead.

- Status: **Not tested. No performance or compatibility claim.**
- User has explicitly raised doubts that 512/1024 will work on the GTX 1650 4 GB card.
- Risk: larger decoded FP32 weight tiles increase temporary VRAM use and may OOM or reduce performance.
- Do not assume these settings are viable. First measure the actual projection tile allocation/peak VRAM and add a safe, reversible test control. Keep 256 as the baseline and preserve an easy rollback.
- Compare the same prompt, seed, dimensions, frame count, steps, LoRAs, and sparse budget. Record wall time, per-step transformer time, peak VRAM, peak system RAM, and whether output completes.
- Test one tile size at a time; do not combine it with attention/MLP kernel changes.

### Projection tile-stage benchmark — CODE PUSHED, READY FOR USER TEST

- Commits: `f2a0d15` (tile-stage instrumentation in streamed GGUF linear), `16a00d3` (per-projection aggregation), `503b753` and `67545dd` (emit timing line from the sampler).
- This is the next test to run in `test_app.py`; it is not another repeat of the broad projection benchmark.
- With `profile_transformer=True`, each Q4_K CUDA projection now records:
  - `read`: host time spent obtaining each raw memory-mapped GGUF row tile.
  - `decode`: CUDA-event time spent decoding the quantized tile to FP32.
  - `matmul`: CUDA-event time spent multiplying activations by the decoded tile.
- CUDA events are collected per tile and synchronized once at the end of each projection call, rather than synchronizing every tile. Profiling overhead is still possible and should be noted.
- The sampler emits an additional `[H3 PROFILE DETAIL] TILE_STAGES` line for QKV, output projection, FC1, and FC2. Existing `test_app.py` profile-detail capture should display it.
- These stage values are component timings; do not sum them with the existing broad projection timers as if they were independent.
- **Not yet runtime-tested.** Verify the first run completes, all 4 steps emit tile-stage lines, values are finite/non-negative, and output quality remains normal. Compare total runtime against the prior baseline because instrumentation adds overhead.
- Keep the same 480×480, 39-frame, 4-step setup, same prompt/seed, same sparse budget and exact same LoRA paths/strengths as the last run. Do not change row tiles, sparse budget, or kernels during this diagnostic run.

### FP16 projection matmul experiment — CODE PUSHED, AWAITING RUN

- The next `test_app.py` run now selects FP16 for the four transformer GGUF projection matrix multiplications (QKV, attention output, FC1, FC2); all other paths remain unchanged.
- GGUF Q4_K tiles are still decoded using the existing FP32 decoder, then cast to FP16 for the experimental matmul. Activations are cast once per projection. Projection outputs are converted back to FP32 immediately.
- FP32 remains the default in the engine and production pipeline. Only the dedicated test app opts into FP16.
- Row tile stays at the existing 2048 setting; sparse attention, budget, sampler, shape, and LoRA controls are unchanged.
- This is a diagnostic experiment, not an assumed optimization. GTX 1650 may not accelerate FP16; compare the same seed/prompt/LoRAs/budget against the prior FP32 baseline. Check completion, output quality, memory, and per-step time.
- No runtime result is claimed until tested on the user's machine.

### Further projection breakdown — NOT TESTED

- Need separate timings for QKV, attention output, FC1, and FC2 projections, and ideally decode versus matmul time.
- Current broad branch timers do not isolate these costs.
- No code change or benchmark has yet established that row-tile overhead is a material bottleneck.

### Attention kernel investigation — NOT TESTED

- Kitchen INT8 attention is enabled for the sparse test.
- No new attention-kernel optimisation has been implemented or benchmarked in this log.

## Rules for recording results

For every run, record:
1. Commit tested and exact configuration (including both LoRAs and strengths).
2. Prompt/seed or a stable prompt identifier.
3. Sparse budget and whether it was fixed across steps.
4. Per-step attention, MLP, and total transformer timings.
5. Total sampler and wall-clock time.
6. Peak CUDA VRAM and peak system RAM, if available.
7. Completion/errors and a brief quality note.

Separate **proposed**, **running**, **completed**, **failed**, and **not tested**. Never infer a test result from code inspection alone.


## FP16 projection matmul experiment — failed
- Status: FAILED on GTX 1650; slower than FP32 and transformer block output raised `FloatingPointError: ... NaN or Inf` during the first step.
- Action: reverted the FP16 projection-matmul implementation and restored the FP32 baseline.
- Do not repeat this FP16 path. No remaining generation steps are needed for this experiment.


## Next isolated experiment: Q4_K FC1 row-tile sizing

- Status: **PUSHED — awaiting user run; not yet tested**.
- Script: `projection_tile_bench.py`.
- Uses the real `blocks.0.mlp.fc1.weight` Q4_K tensor and identical FP32 activations for each candidate.
- Compares CUDA row tiles 128, 256, 512, and 1024; reports wall time, decode time, matmul time, peak CUDA allocation, and max output difference against tile 128.
- Default workload: 256 activation tokens, one warmup plus two measured repetitions per tile.
- This is a short projection-only benchmark; it does not load the text encoder, run the transformer, decode video/audio, or write intermediate files.
- Purpose: establish the best GTX 1650-safe tile size before implementing a fused Q4_K decode+matmul kernel. No full video rerun is requested.


## GTX 1650 Q4_K FC1 row-tile benchmark — user result

- Status: **PASS** (run by user on NVIDIA GeForce GTX 1650).
- Tensor: `blocks.0.mlp.fc1.weight`, shape [28672, 5376], 256 activation tokens.
- Wall times: tile 128 = 0.4434 s; 256 = 0.2524 s; 512 = 0.1479 s; 1024 = 0.1048 s.
- Tile 1024 is 4.23x faster than tile 128; peak CUDA allocation 102.8 MB.
- Max absolute output difference from tile 128: approximately 6.3e-5.
- Action: set `CUDA_MIN_ROW_TILE = 1024` for CUDA streamed projections. CPU row tiling is unchanged.
- This applies the measured tile size to transformer projections; it is not a claim that full-video generation is already 4.23x faster. Full pipeline impact remains unmeasured.
