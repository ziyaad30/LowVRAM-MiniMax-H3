# MiniMax-H3 Studio — Working Notes

**Repository:** `ziyaad30/LowVRAM-MiniMax-H3`  
**Active branch:** `clean/proto-beta-runtime`  
**Last updated:** 2026-12-12  
**Purpose:** Persistent handover notes. Read this before changing code or asking the user to repeat project context.

---

## 1. Non-negotiable workflow rules

1. **Inspect the exact file the user is running before editing anything.** The current experimental Studio launcher is `proto_beta_app.py`; do not assume `app.py`, `beta_app.py`, `test_app.py`, or another prototype is the active UI.
2. Trace a setting end-to-end: HTML/UI control → event handler → save/restore → request payload → backend validation → pipeline argument. Do not declare persistence fixed after checking only one layer.
3. **Preserve existing controls and workflows.** Never remove, replace, rename, or repurpose existing UI controls (especially either LoRA slot or **SAVE SETTINGS**) unless explicitly requested.
4. Make the smallest targeted change. Do not rewrite unrelated files or "clean up" working code as part of a focused fix.
5. After a GitHub edit, fetch the exact file again from the target branch and verify the changed content. Report the commit and what was actually verified.
6. Distinguish code inspection, automated tests, and user-run generation. Never call something runtime-tested if it was only fetched or inspected.
7. The user runs Python scripts with the **PyCharm Run button**. Give that as the primary run method; do not make PowerShell commands the normal workflow.
8. Keep logs concise. Avoid flooding the user with diagnostics or asking for long output.
9. Do not write intermediate latent/debug `.pt` files. Keep experimental changes isolated and prefixed/clearly identified.
10. Preserve this file and `EXP_VDN_NOTES.md`, `TESTS.md`, and `BETA.md` (if present). Update notes deliberately; do not overwrite other project logs.

## 2. Current app and ports

- **Current experimental Studio:** `proto_beta_app.py`
- It imports and wraps the existing `test_app.py` in-process; it patches the sparse attention function only in that process.
- **Port:** 7876
- **Run:** open `proto_beta_app.py` in PyCharm and click Run.
- Original `test_app.py` / port 7874 remains the unpatched baseline. Other debug/prototype apps are separate; do not silently switch the user's active app.
- `proto_beta_app.py` contains an embedded page string and JavaScript. Its UI controls and save behavior therefore need to be inspected in this file, not assumed to live in `templates/index.html` or `static/app.js`.

## 3. SAVE SETTINGS — existing workflow, must preserve

The active `proto_beta_app.py` has an explicit **SAVE SETTINGS** button:

- Button: `id="saveConfig"`
- Handler: `$('saveConfig').onclick=savePrefs`
- Storage key: `h3.proto.beta.settings.v1`
- `savePrefs()` stores a JSON object in browser `localStorage` and displays “Settings saved in this browser.”
- `restorePrefs()` reads that object on page startup, restores values, restores T2V/I2V mode, then refreshes geometry.
- This is a deliberate user-triggered Save Settings workflow. **Do not replace it with autosave or remove the button.**
- Persistence is per browser profile on that machine. It is not server-side storage and is not synced across browsers/devices.
- Browser file-input uploads (first/last reference images) are not persisted; browsers do not allow restoring a local file selection from localStorage.

Current saved setting IDs in `prefIds`:
- `prompt`, `width`, `height`, `frames`, `steps`, `seed`
- `videoShift`, `audioShift`
- `budget`, `cudaRowTile`
- `turboPath`, `turboStrength`
- `mysticPath`, `mysticStrength`
- `mode` is stored separately in the same object.

When adding a new persistent UI setting, add it to the save/restore path and verify both directions. If the saved object format changes, add a safe migration; do not discard existing user settings.

### Current defaults / known preferences

- Video shift: **6.0** (user compared 6.0 vs 12.0; 12.0 appeared to blur/skew fine background details; 6.0 is the user's chosen setting).
- Audio shift: **3.0**.
- VDN window radius: **1**.
- Default test canvas in launcher: 480×480, 39 frames, 4 steps. These are defaults, not global hard limits on denoising steps.
- The backend accepts user-supplied steps and rejects values below 1. **Do not hardcode a maximum or force a fixed step count.**
- Width and height must be multiples of 32.
- Frame snapping in the UI uses `5 + 17*n`; it does not mean the app is limited to 39 frames. Backend validation should remain consistent with the actual supported frame range and token layout.

## 4. Hardware and environment

- GPU: NVIDIA GeForce GTX 1650, 4 GB VRAM (SM75).
- System RAM: 16 GB.
- Python: 3.12.12.
- PyTorch: 2.9.0+cu126.
- Triton: 3.2.0.
- Environment: `wan_312_triton32`.
- Checkpoint: `C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\minimax_h3_fl2va_pruned-Q4_K.gguf`
- LoRA directory: `C:\Users\User\PycharmProjects\pythonProject\models\loras\`

## 5. LoRA slots — preserve the two independent choices

There are exactly two independent optional slots. One adapter from each slot may be enabled together.

### Turbo slot
- LightX2V Turbo **or** Larry Turbo.
- Do not conflate the two adapters.
- Original Larry file: `minimax_h3_turbo_v4_step600_ema.safetensors`
- Pruned Larry file: `minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors`
- LightX2V example: `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`

### Style slot
- Mystic V5 **or** Majestic V3.2 B.
- Mystic example: `Mystic-V5.safetensors`
- Majestic example: `Majestic_V3.2_B.safetensors`

UI identifiers in the current prototype:
- Turbo: `turboPath`, `turboStrength`
- Style: `mysticPath`, `mysticStrength`

Backend request fields:
- `turboPath`, `turboStrength`
- `mysticPath`, `mysticStrength`

Router: `engine/h3_turbo_lora_router.py`
- `load_h3_turbo_lora`: Larry-pruned schema → Larry-pruned loader; otherwise the existing ComfyUI fused-projection loader for LightX2V Turbo.
- `load_h3_style_lora`: Majestic schema → Majestic loader; otherwise Mystic V5 loader.
- **Never route Majestic through the Turbo loader.**
- Pipeline composes the two independently through `H3CombinedLoRA` in `engine/h3_multi_lora.py`.
- Do not delete the Turbo control when adding or changing the Style control, or vice versa.

### Loader validation evidence (user-provided log)

The user previously supplied a run log showing:
- Larry-pruned validated: 416 tensors / 208 A-B pairs, rank 64, alpha=rank.
- Majestic V3.2 B validated: 210 modules, mixed ranks 16/32, per-module alpha.
- Both global audio adapters for Majestic loaded to CPU.
- Both token-refiner adapter sets loaded.
- Generation proceeded to denoising step 1/4 and began loading transformer block adapters.

This confirms validation and early loading progressed. It does **not** by itself prove full generation completed or that both LoRA deltas produced the expected visual/audio effect. Do not overstate it.

## 6. VDN-inspired sparse attention

- This is an isolated frame-aware sparse attention experiment, **not** a full VDN-H3 port.
- Launcher: `proto_beta_app.py`; attention implementation: `exp_vdn_sparse_attention.py`.
- Current `WINDOW_RADIUS = 1`.
- For each video query tile, route construction keeps:
  1. all non-video keys (text/audio) dense;
  2. video keys in the local temporal window;
  3. first and last video-frame keys as anchors;
  4. remaining budget selected by pooled Q/K similarity.
- Token/frame boundaries must come from the actual packed sequence and actual canvas geometry. Do not assume 900 tokens/frame for every resolution. For a 480×480 canvas, the current patch geometry yields 900 tokens/frame.
- Keep radius 1 as the current baseline. Radius 2 is not established as faster or better.
- The original `test_app.py` path must remain unchanged by the experimental monkey patch.

## 7. User-tested generation result

User-reported completed T2V result:
- Resolution: **576×288**
- Frames: **90**
- Steps: **4**
- Runtime: **00:15:52**
- Sampler: Euler
- Video shift: 6.0
- Audio shift: 3.0
- Turbo: LightX2V Turbo, strength 1.0
- Style: Mystic V5, strength 0.7
- VDN window radius: 1
- CUDA projection row tile: 256
- Checkpoint: Q4_K
- User described quality as good (not high).

Do not confuse this with 576×864. The recorded result is 576×288.

Other user-reported observation:
- Video shift 12.0 took about the same time as 6.0 (~13:25 vs ~13:26) but made fine background details look blurred/skewed. The user's preferred shift is 6.0.

## 8. Projection / performance facts

- The Q4_K FC1 row-tile benchmark on the GTX 1650 used `blocks.0.mlp.fc1.weight`, shape [28672, 5376], with 256 activation tokens.
- Measured wall times: tile 128 = 0.4434 s; 256 = 0.2524 s; 512 = 0.1479 s; 1024 = 0.1048 s.
- Tile 1024 was 4.23× faster than tile 128 in that isolated benchmark; peak CUDA allocation 102.8 MB; max absolute output difference about 6.3e-5.
- This is an isolated projection benchmark, **not** proof of a 4.23× full-video speedup.
- `TESTS.md` is the detailed profiling/experiment ledger. Consult it before repeating tests.
- An FP16 projection-matmul experiment failed on the GTX 1650 (slower and produced NaN/Inf); it was reverted. Do not repeat that path without a materially different implementation and explicit reason.

## 9. Repository areas

- `proto_beta_app.py`: current experimental Studio launcher and embedded UI.
- `test_app.py`: underlying test app / pipeline integration used by the launcher.
- `exp_vdn_sparse_attention.py`: experimental sparse routing implementation.
- `engine/h3_turbo_lora_router.py`: independent Turbo and Style adapter routing.
- `engine/h3_multi_lora.py`: combined independent LoRA application.
- `engine/h3_larry_pruned_lora.py`: Larry-pruned adapter loader.
- `engine/h3_majestic_lora.py`: Majestic V3.2 B loader.
- `engine/h3_mystic_lora.py`: Mystic V5 loader.
- `TESTS.md`: detailed benchmark and test history.
- `EXP_VDN_NOTES.md`: earlier VDN experiment design notes.

## 10. Before committing any change

Use this checklist:

- [ ] Confirm active branch and exact launcher/file the user is running.
- [ ] Fetch the current target file(s); inspect the actual code and existing controls.
- [ ] Identify dependencies and callers before changing a function or field.
- [ ] Preserve both LoRA slots and the **SAVE SETTINGS** button.
- [ ] For settings changes, verify UI → save → reload/restore → request payload → backend → pipeline.
- [ ] Keep defaults and validation consistent across UI and backend.
- [ ] Do not impose arbitrary step/frame limits; validate only real model/geometry constraints.
- [ ] Run focused static/automated checks where available; do not trigger a long generation unless necessary.
- [ ] Push only the requested scope.
- [ ] Fetch the pushed file(s) from the same branch and verify the exact result.
- [ ] State clearly what was verified and what still requires the user's runtime test.

**Current status note:** This document records repository state and user-provided test evidence. It is not a claim that every current feature has just been re-run on the user's PC.


## 11. Current routing-scaling diagnosis and pushed experiment (2026-12-11)

- The user's runtime log `[H3 ROUTE] frame-aware sparse router ACTIVE` comes from `exp_vdn_sparse_attention.py`.
- The active `proto_beta_app.py` imports that function and monkey-patches `engine.h3_sparse_native.attention.sparse_video_attention` in-process. The normal call in `engine/h3_transformer_ops.py` therefore reaches the experimental implementation at runtime. Do not mistake the static import in the transformer file for proof that the baseline router is running.
- The previous frame-aware router pooled Q/K into 64-token and 32-token tiles, then computed every video-query-tile × every video-key-tile similarity before top-k. `query_chunk=64` limited temporary score memory but did not reduce the all-pairs computation. This routing score calculation ran again for every transformer block and denoising step.
- Pushed experimental change in `exp_vdn_sparse_attention.py` on `experiment/exact-chunked-routing`: replace all-video-key top-k scoring with a bounded frame-candidate search. It scores each video query tile against at most 16 evenly spaced frame representatives, selects up to 8 global candidate frames per query, and adds the key tiles overlapping those frames. The existing local temporal window and first/last-frame anchors remain mandatory. The native INT8 sparse attention kernel and packed route format are unchanged.
- The existing `video_budget` still influences how many global frames are selected, but the global selection is capped at 8 frames. This is an intentional experimental trade-off; do not describe it as exact equivalence to the previous pooled all-key top-k router. Visual/audio quality must be checked by the user.
- **Important remaining limitation:** the current native `BlockSparseRoute` representation and cached mandatory geometry still allocate dense query-by-key-shaped route/mask tensors. This change removes the all-pairs QK similarity matrix; it does not yet remove every O(query_tiles × key_tiles) route-construction allocation. If generation time barely changes, inspect/replace that route representation next rather than repeating chunk-size tests.
- Runtime diagnostic now reports `global_frame_candidates=16` and `max_selected_global_frames=8`; the old `query_chunk` argument is retained only for call-site compatibility and no longer controls routing.
- Do not claim this has been GPU/runtime tested. The user must run the existing experimental launcher with the same prompt/settings and report elapsed time plus visual/audio quality, ideally comparing the same frame count and settings against the previous baseline.
- Latest pushed code commits: `eaf55c0` (bounded candidate routing) and `f7687ef` (diagnostic clarification). Notes update follows separately.


## 12. Bounded-router first-run shape bug and fix (2026-12-11)

- User's first run after the bounded frame-candidate routing change failed with: `The size of tensor a (74) must match the size of tensor b (80) at non-singleton dimension 2`.
- Cause: `mandatory_count` / `optional_count` are already indexed only over video query tiles (the geometry builder creates query rows from `q0` to `nq`). The new code mistakenly sliced `optional_count[:, :, q0:]` a second time when calculating selected frame ranks. That shortened the query dimension (e.g. 80 → 74) and no longer matched `frame_scores`.
- Fix pushed in `exp_vdn_sparse_attention.py`: use `optional_count` directly; do not slice by `q0` again. No algorithm or settings changed.
- Commit: `4ff27b9`. File was fetched again after the update to verify. Runtime still needs user's rerun.


## 13. Bounded frame-candidate routing — plain-language explanation (2026-12-11)

Purpose: reduce the work spent deciding which video frames should attend to which other frames, especially as frame count grows.

### Before this change
- For each video query tile, the router compared its pooled query against practically all video key tiles to find globally useful connections.
- Splitting those comparisons into chunks (for example, `query_chunk=64`) limited temporary memory, but still performed the same broad all-pairs search. Smaller chunks did not remove the underlying amount of comparison work.

### After this change
- The router first chooses up to 16 representative frames spread across the video.
- It scores a query tile against those representatives rather than every video key tile.
- It can select up to 8 global candidate frames for that query.
- It still includes the local temporal window and first/last-frame anchors, and retains dense access to non-video keys (such as text/audio).
- The selected global frames contribute their overlapping key tiles to the sparse route.

A simple analogy: previously, each frame effectively searched the whole crowd; now it checks a small set of representatives, while still keeping nearby people and the important first/last positions in view.

### What this is expected to achieve — and what it does not prove
- Expected: reduce global routing-score work and improve scaling for longer videos.
- Not proven yet: faster end-to-end video generation on the user's GTX 1650. Only a same-settings user run can establish that.
- This is an approximation, not an exact reproduction of the old all-key top-k selection. Some useful distant-frame connections could be missed; inspect both visual and audio quality.
- The route representation still creates dense query-by-key-shaped route/mask structures. If end-to-end time remains close to the previous ~14-minute 608×320, 90-frame, 4-step baseline, the next investigation is those remaining dense route-construction allocations—not another round of query-chunk-size tuning.

### Current test status
- The first-run dimension mismatch (74 vs 80) was traced to slicing `optional_count` twice and fixed by using it directly (see section 12).
- The fix was fetched and verified in the repository, but the corrected version has not yet been confirmed by a successful user runtime run.
- Next useful evidence: run `proto_beta_app.py` with the same 608×320, 90-frame, 4-step settings as the previous baseline; report elapsed time and whether visual/audio quality is acceptable. Do not call the change a speedup until that comparison is complete.

## 14. Reusable route-allocation diagnostic — 2026-12-11

- Keep one reusable root-level **`debug.py`** for this investigation. Do not create a new one-off debug script for each experiment; extend this file deliberately if another diagnostic is needed.
- Added and pushed `debug.py`. Run it with the PyCharm Run button from the repository root.
- It benchmarks only `exp_vdn_sparse_attention.build_frame_aware_route()` using synthetic CUDA Q/K tensors. It does **not** load model weights, start Flask, run a generation, load the native attention DLL, change runtime code/settings, or write files.
- Default geometry matches the recent T2V comparison: 608×320, 90 displayed frames, 24 FPS, 4-step run geometry, 30% sparse budget, window radius 1. The script derives H3 latent-frame count, video tokens/frame, audio prefix rows, and packed sequence length from those constants.
- It reports cold route-build time, cached/warm route-build times, peak extra CUDA allocation, major dense route tensor sizes, and the largest CUDA allocation operations from one separate PyTorch profiler pass.
- The profiler pass is diagnostic and is excluded from the reported route timings. Its overhead must not be treated as generation time.
- User can change the constants at the top of `debug.py` for a different T2V geometry. Keep output to the single compact JSON record.
- **Requested result:** run `debug.py` once in the normal `wan_312_triton32` environment and paste the final JSON line. This will show whether route construction itself is expensive and which dense tensors/ops account for allocation pressure before any optimization is attempted.
- This is a diagnostic script only. No router or generation implementation has been modified, and no speedup is claimed until the measurements are reviewed.


## 15. Reusable sparse-attention stage diagnostic — 2026-12-11

- Extended the existing root-level `debug.py`; do not create another one-off diagnostic script.
- The script now compares 190 and 225 spatial tokens/frame at the same 90 displayed-frame geometry, using synthetic CUDA Q/K/V tensors.
- It reports separately:
  - Frame-aware route-build time.
  - INT8 Q/K/V quantization time.
  - Native INT8 sparse-attention call time.
  - Average and maximum selected key tiles per video query tile.
- Each stage has one warm-up where needed and three timed runs. The first native attention call is excluded from timing to avoid including one-time DLL/kernel setup.
- The script does not load model weights, start Flask, run generation, modify runtime settings, or write files. It does load/use the native attention DLL because measuring the actual sparse kernel requires it.
- Output is one compact JSON line. Run with the existing `wan_312_triton32` environment and paste that line.
- These are synthetic stage-isolation measurements, not end-to-end generation timings. Compare the two cases to identify whether the additional spatial tokens primarily increase routing, quantization, or native attention cost. Do not change runtime code until the result is reviewed.
- Commit: `7d2d8cb` (debug script extension); notes update follows.


## 16. Native sparse-kernel scaling and budget sweep (2026-12-11)

- User's GTX 1650 synthetic stage timings show warm route construction and Q/K/V quantization are small relative to the native sparse-attention call: 190 tokens/frame = 9.3 ms route, 11.2 ms quantization, 254.2 ms attention; 225 tokens/frame = 10.7 ms route, 12.3 ms quantization, 327.8 ms attention.
- Increasing from 190 to 225 tokens/frame raised native attention time about 29%, while video query tiles rose 17.5% and average selected key tiles/query rose about 13.3%. The native kernel's increased selected tile work is the next optimization target; this does not prove arithmetic is the only cost.
- The wrapper's timed native call allocates its output tensor and launches the compiled sparse kernel. Quantization is measured separately; the route is reused during timed calls.
- Extend the same root debug.py (no new script) to sweep video_budget = 0.15, 0.20, 0.25, 0.30 at both 190 and 225 tokens/frame. Compare selected route density with native attention time.
- Diagnostic only: lower budgets may omit useful long-range frame connections and affect video/audio quality. Do not change production defaults until a generated result is visually and audibly checked.


## 17. Native sparse tile-geometry comparison (2026-12-11)

- The budget sweep established that native attention time falls with selected key-tile count. Next investigate whether GTX 1650's current 64Q x 32KV fine-route kernel is the fastest available geometry.
- Extended the same root debug.py to benchmark the current 64Q x 32KV route against carrier-compatible 64Q x 64KV and 128Q x 64KV geometries, using synthetic Q/K/V and 225 tokens/frame at 15% budget.
- 32KV route entries are unioned in pairs to form 64KV entries; this preserves selected keys but may add keys. 128Q routes union adjacent 64Q query rows. Candidate geometries are attempted directly through the native wrapper with optional device self-test validation bypassed; unsupported native geometries are recorded as per-candidate failures.
- Diagnostic only: no production router, attention geometry, UI, or budget changes. A coarser geometry may reduce loop overhead but increase attended keys.
- The user's actual 15% video test remains important for quality validation; synthetic timing cannot establish a safe default.


## 18. Geometry diagnostic validation fix (2026-12-11)

- The first geometry diagnostic incorrectly passed `validate_geometry=True`. That invokes `_runtime_sparse_route`, which imports `engine.h3_sparse_native.selftest`; this repository does not contain `selftest.py`, so the benchmark failed before reaching the native kernel.
- Corrected both warm-up and timed benchmark calls in `debug.py` to `validate_geometry=False`, matching the existing production adapter. The known production geometry is exercised directly; candidate geometries are tested by the native call itself and errors are reported per candidate.
- No production files changed. This corrects the diagnostic only; it does not implement the missing optional geometry self-test module.


## 19. Restore native self-test and enforce production geometry validation (2026-12-11)

- Root cause: `engine/h3_sparse_native/int8_attention.py` imports `.selftest` for dense availability, sparse geometry checks, packed dense checks, and chunk-scaled-V checks, but this standalone package did not contain `selftest.py`. The native adapter therefore had unresolved runtime imports whenever those validation paths were used.
- Restored the numerical self-test implementation from the previously referenced `Zironic/H3-Optimizations` source, adapting its cache key to this standalone loader and removing optional fused-Q/V-staging test dependencies that are not shipped in this repository.
- The standalone adapter's actual production route is **64Q x 32KV**, not the upstream project's 64Q x 64KV / 128Q x 64KV production geometry. The self-test production gate now checks 64Q x 32KV specifically; it does not approve production based on an unrelated geometry.
- Restored dense INT8-vs-FP32-SDPA checking and per-geometry full-route numerical checks. Geometry failures are recorded independently; the production gate requires the actual 64Q x 32KV geometry to pass.
- Changed `engine/h3_sparse_native/attention.py` to request `validate_geometry=True`. Production no longer bypasses the device self-test. The first use performs the self-test and refuses the native route if its real production geometry fails.
- Restored the matching upstream `v_staging.py` producer and the original chunk-scaled-V numerical test as well. The optimization is enabled only when the DLL exposes every required chunk-scaled symbol and the bit-identical device test passes; otherwise the established safe path remains in use.
- Added a reusable self-test mode to the existing root `debug.py`: set `RUN_NATIVE_SELFTEST_ONLY = True` and run it from PyCharm. It force-runs the device checks, then calls the production adapter smoke test, and prints one compact JSON result. Default remains `False`, so the existing timing benchmark is unchanged.
- The existing `debug.py` synthetic kernel benchmarks intentionally keep `validate_geometry=False` to isolate candidate kernel timings; this is diagnostic-only and does not change the production gate.
- **Not yet CUDA-verified:** GitHub-side inspection confirms the missing imports now resolve to local files, but only a run on the user's GTX 1650 can prove the native 64Q x 32KV self-test passes. If it fails, keep validation enabled and inspect the compact failure detail rather than restoring the bypass.
- Commits: `64546a9` (restore self-test), `45f1ca7` (enable production geometry validation), followed by standalone cleanup.


## 20. Enforce native validation in the beta runtime router (2026-12-11)

- Traced the actual beta call path: `proto_beta_app.py` monkey-patches `test_app` to call `exp_vdn_sparse_attention.sparse_video_attention()`. The bounded frame-aware router is therefore the production beta route; it was not disconnected.
- Found the real integration defect: both the experimental generation call and its smoke test passed `validate_geometry=False`, bypassing the self-test gate even though the standalone adapter had been changed to validate geometry.
- Changed both calls to `validate_geometry=True`. The actual 64Q x 32KV route now goes through the restored device self-test before native execution. No route algorithm, token budget, generation setting, or production tile geometry was changed.
- User's GTX 1650 self-test result already confirms the 64Q x 32KV geometry passes numerically. The beta runtime must still be exercised after this change to confirm the integrated path.

## 21. Native validation integration and longer-video milestones (2026-12-11)

### Code change just validated by the user
- In `exp_vdn_sparse_attention.py`, changed both the production frame-aware sparse-attention call and its smoke-test call from `validate_geometry=False` to `validate_geometry=True`.
- This closes the integration gap: `proto_beta_app.py` monkey-patches the beta runtime to use `exp_vdn_sparse_attention.sparse_video_attention()`, so the experimental router is the actual beta generation path. Previously, that path bypassed the native geometry self-test even though the standalone adapter had validation enabled.
- No routing algorithm, attention budget, tile geometry, generation step count, resolution, or other generation setting was changed by this fix.
- User ran the beta app successfully after the change on a GTX 1650. This confirms the integrated validation path did not prevent generation. The user's earlier standalone native self-test also passed the production 64Q x 32KV geometry.
- Code change purpose: correctness/safety gate, **not a direct speed optimization**.

### User-reported generation results after the fix
- **608×320, 90 frames, 4 steps:** total time **14:01**. Text-encoder start through end of transformer blocks: **12:51**. User reported quality was slightly, but noticeably, better. This is a successful end-to-end beta runtime result with validation enabled.
- **640×352, 220 spatial tokens/frame, 3.75 seconds:** user observed an in-progress ETA of **23–25 minutes**. This was described as encouraging compared with earlier performance. This is an ETA observation only; no completed elapsed time or final quality result has yet been supplied. Do not record it as a completed benchmark.
- **608×320, 107 frames, 4.46 seconds:** user observed an in-progress ETA of **22–24 minutes**. This is close to the user's next target of approximately 5 seconds. This is also an ETA observation only; no completed elapsed time or final quality result has yet been supplied.
- The 608×320, 90-frame result is the user's current milestone: good generation with slightly improved quality on the GTX 1650. The next milestone is 107 frames at the same 608×320 canvas (4.46 seconds), approaching the 5-second goal.
- Keep the current working settings and route unchanged while these longer runs are being evaluated. Do not infer a speedup from ETAs alone; compare completed runs with matching settings and record final elapsed time and quality.
- Main unresolved performance target remains scaling above 200 spatial tokens/frame. Synthetic tests previously showed native sparse-attention time increasing from about 254 ms at 190 tokens/frame to about 328 ms at 225 tokens/frame; lower video budgets reduced synthetic kernel time but have not been validated for generated-video quality. Do not lower the production budget until a controlled generation comparison confirms acceptable visual/audio quality.



## 22. Completed 107-frame generation milestone (2026-12-12)

- User completed the **608×320, 107-frame, 4-step** T2V run on the GTX 1650.
- Total generation time: **00:24:04**.
- Text-encoder start through end of transformer blocks: **00:22:40**.
- User reported quality was slightly improved again, consistent with the 90-frame result.
- Important motion observation: the additional frames made the woman's movement look more natural and less rushed. The action has more temporal room to unfold; this is a meaningful motion-quality improvement, not merely a detail/sharpness change.
- This is a completed user-run result, unlike the earlier 22–24 minute ETA recorded in section 21.
- Comparison with the earlier 608×320, 90-frame run: 90 frames completed in 14:01, with 12:51 from text encoder through transformer blocks. The 107-frame run took 24:04 total, with 22:40 for that same reported stage. The increase is substantial relative to the 17 additional displayed frames and needs investigation.
- Keep the current generation settings and sparse-attention route unchanged while diagnosing. Do not trade away the observed natural motion or quality for a speculative speed improvement.
- Next investigation: trace how displayed frame count maps to latent frame count, packed sequence length, attention route density, and per-block/per-step work for 90 versus 107 frames. Use actual runtime geometry/logs and the existing debug.py; do not assume the extra 17 frames alone explain the increase.
