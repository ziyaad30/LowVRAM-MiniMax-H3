"""Fixed-budget Q4_K FL2VA T2V sparse-attention comparison app.

Run: python test_app.py
Fixed generation: 480x480, 39 frames, 4 Euler steps, 24 FPS.
The selected sparse-attention budget is held constant for every sampling step.
"""
from __future__ import annotations

import contextlib
import logging
import math
import sys
import secrets
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file

from management.settings import SETTINGS
from engine.pipeline import H3Pipeline
import engine.h3_stream_linear as h3_stream_linear
from engine.h3_engine import CUDA_ROW_TILE_OPTIONS, DEFAULT_CUDA_ROW_TILE
from engine.h3_sparse_native.attention import smoke_test


Q4_MODEL_PATH = SETTINGS.model_path.with_name(
    SETTINGS.model_path.name.replace("Q3_K", "Q4_K")
)
WIDTH = 480
HEIGHT = 480
FRAMES = 39
FPS = 24
STEPS = 4
SAMPLER = "euler"
PORT = 7874
BUDGETS = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.0)

app = Flask(__name__)
# Keep Flask's frequent /api/state polling requests out of the test console.
logging.getLogger("werkzeug").setLevel(logging.ERROR)
_lock = threading.RLock()
_active_pipeline: H3Pipeline | None = None
_state = {
    "state": "idle", "worker_active": False, "stage": "Ready",
    "completed": 0, "total": STEPS * 50, "elapsed_seconds": 0.0,
    "result": None, "error": None, "profile_summary": "", "profile_detail_summary": "",
}


class _ProfileCapture:
    """Hide profiler lines from console and expose them in the test UI."""
    def __init__(self, original):
        self.original = original
        self.pending = ""
    def write(self, value):
        self.pending += str(value)
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line.lstrip().startswith("[H3 PROFILE DETAIL]"):
                with _lock:
                    _state["profile_detail_summary"] = (_state.get("profile_detail_summary", "") + line + "\n")[-12000:]
            elif line.lstrip().startswith("[H3 PROFILE]"):
                with _lock:
                    _state["profile_summary"] = (_state.get("profile_summary", "") + line + "\n")[-12000:]
            else:
                self.original.write(line + "\n")
        return len(value)
    def flush(self):
        if self.pending:
            line = self.pending
            if line.lstrip().startswith("[H3 PROFILE DETAIL]"):
                with _lock:
                    _state["profile_detail_summary"] = (_state.get("profile_detail_summary", "") + line + "\n")[-12000:]
            elif line.lstrip().startswith("[H3 PROFILE]"):
                with _lock:
                    _state["profile_summary"] = (_state.get("profile_summary", "") + line + "\n")[-12000:]
            else:
                self.original.write(line)
            self.pending = ""
        self.original.flush()
    @property
    def encoding(self): return getattr(self.original, "encoding", "utf-8")
    def isatty(self): return self.original.isatty()
    def fileno(self): return self.original.fileno()

def _generate_with_profile_capture(pipeline, **kwargs):
    with contextlib.redirect_stdout(_ProfileCapture(sys.stdout)):
        return pipeline.generate(**kwargs)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · Fixed Sparse Q4_K Test</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1017;color:#e8edf5;font:14px Segoe UI,Arial,sans-serif}
main{max-width:1200px;margin:auto;padding:28px 22px;display:grid;grid-template-columns:minmax(340px,1fr) minmax(360px,1fr);gap:18px;align-items:start}
h1{grid-column:1/-1;font-size:23px;margin:0}.sub{grid-column:1/-1;color:#91a0b4;font-size:12px}
.panel{background:#151e2a;border:1px solid #304054;border-radius:13px;padding:18px}
.metricgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}
.metric{background:#0e151e;border:1px solid #29394c;border-radius:9px;padding:11px}
.metric span{display:block;color:#8c9db2;font-size:9px;letter-spacing:1px;font-weight:800}
.metric b{display:block;margin-top:5px;font-size:15px}
label{display:block;color:#91a0b4;font-size:10px;font-weight:800;letter-spacing:1px;margin:14px 0 6px}
input,select,textarea{width:100%;background:#0b1119;border:1px solid #344255;border-radius:8px;color:#e8edf5;padding:11px;font:14px Segoe UI,Arial}
textarea{min-height:95px;resize:vertical;line-height:1.5}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.path{font-size:11px;overflow-wrap:anywhere;color:#aebdd0;margin-top:8px}
button{border:0;border-radius:8px;padding:12px 18px;background:#8bb6ff;color:#101a28;font-weight:850;cursor:pointer}
button:disabled{opacity:.4;cursor:not-allowed}button.cancel{background:#42232d;color:#ffb3c0;border:1px solid #77404e}
.actions{display:flex;gap:10px;margin-top:17px}
.meta{display:flex;justify-content:space-between;gap:12px;color:#9cabc0;font-size:11px}
.track{height:18px;background:#080d13;border:1px solid #344255;border-radius:99px;overflow:hidden;margin:12px 0}
.fill{height:100%;width:0;background:linear-gradient(90deg,#548de7,#8bb6ff);transition:width .2s}
#stage{font-weight:750;color:#dce8f8;margin-top:14px;min-height:20px}
video{width:100%;max-height:440px;background:#000;border-radius:9px;margin-top:14px}
#videoPanel[hidden]{display:none}
@media(max-width:800px){main{grid-template-columns:1fr;padding:18px 12px}h1,.sub{grid-column:1}.metricgrid{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main>
<h1>MiniMax H3 · Q4_K Fixed Sparse Test</h1>
<div class="sub">T2V only · 480 × 480 · 39 frames · 4 Euler steps · fixed attention budget on every step</div>
<section class="panel">
 <div class="metricgrid">
  <div class="metric"><span>CHECKPOINT</span><b>Q4_K</b></div>
  <div class="metric"><span>GENERATION</span><b>480 × 480</b></div>
  <div class="metric"><span>FRAMES</span><b>39 · 24 FPS</b></div>
  <div class="metric"><span>SAMPLER</span><b>Euler · 4 steps</b></div>
  <div class="metric"><span>VIDEO VAE</span><b>Configured</b></div>
  <div class="metric"><span>AUDIO VAE</span><b>Configured</b></div>
 </div>
 <label for="prompt">PROMPT</label>
 <textarea id="prompt">A cinematic close-up of a musician playing piano in a warmly lit room, natural performance and synchronized sound.</textarea>
 <div class="row">
  <div><label for="seed">SEED (-1 = RANDOM)</label><input id="seed" type="number" min="-1" step="1" value="42"></div>
  <div><label for="budget">FIXED SPARSE ATTENTION</label><select id="budget">
   <option value="0.15" selected>15% sparse</option><option value="0.20">20% sparse</option>
   <option value="0.25">25% sparse</option><option value="0.30">30% sparse</option>
   <option value="0.40">40% sparse</option><option value="0.50">50% sparse</option>
   <option value="1.00">Dense (100%)</option>
  </select></div>
 </div>
 <label for="cudaRowTile">CUDA PROJECTION ROW TILE</label>
 <select id="cudaRowTile">
  <option value="128">128</option><option value="256" selected>256 · Default</option>
  <option value="512">512</option><option value="1024">1024</option>
 </select>
 <label for="turboPath">FL2VA TURBO LoRA PATH · OPTIONAL</label>
 <input id="turboPath" type="text" placeholder="Full path to FL2VA Turbo .safetensors">
 <div class="row"><div><label for="turboStrength">TURBO STRENGTH</label><input id="turboStrength" type="number" min="0" step="0.05" value="1"></div><div></div></div>
 <label for="mysticPath">MYSTIC-V5 LoRA PATH · OPTIONAL</label>
 <input id="mysticPath" type="text" placeholder="Full path to Mystic-V5 .safetensors">
 <div class="row"><div><label for="mysticStrength">MYSTIC-V5 STRENGTH</label><input id="mysticStrength" type="number" min="0" step="0.05" value="0.9"></div><div></div></div>
 <div class="path">Video VAE: __VIDEO_VAE__</div>
 <div class="path">Audio VAE: __AUDIO_VAE__</div>
 <div class="path">Q4_K checkpoint: __MODEL__</div>
 <div class="actions"><button id="run">RUN FIXED-BUDGET TEST</button><button class="cancel" id="cancel" disabled>CANCEL</button></div>
</section>
<div>
 <section class="panel">
  <div class="meta"><b id="state">IDLE</b><span>Elapsed <b id="elapsed">00:00:00</b></span></div>
  <div class="track"><div class="fill" id="fill"></div></div>
  <div class="meta"><span id="blocks">0 / 200 transformer blocks</span><span id="percent">0%</span></div>
  <div id="stage">Ready to run.</div>
 </section>
 <section class="panel" style="margin-top:14px">
  <div class="meta"><b>TRANSFORMER PROFILE</b><button id="copyProfile" disabled>COPY PROFILE</button></div>
  <pre id="profileSummary" style="white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c9dc;font:11px Consolas,monospace;margin:12px 0 0">Profile appears here after each step.</pre>
  <div class="meta" style="margin-top:16px"><b>PROJECTION PROFILE DETAIL</b></div>
  <pre id="profileDetailSummary" style="white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c9dc;font:11px Consolas,monospace;margin:12px 0 0">Projection timings appear here after each step.</pre>
 </section>
 <section class="panel" id="videoPanel" hidden><video id="video" controls playsinline></video></section>
</div>
</main>
<script>
const $=id=>document.getElementById(id);let poll=null;
const clock=s=>{s=Math.max(0,Math.floor(Number(s)||0));return [Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(v=>String(v).padStart(2,'0')).join(':')};
function render(s){
 const active=!!s.worker_active||['queued','running','cancelling'].includes(s.state);
 $('state').textContent=(s.state||'idle').toUpperCase();$('elapsed').textContent=clock(s.elapsed_seconds);
 $('stage').textContent=s.error?'FAILED · '+s.error:(s.stage||'');
 const profile=s.profile_summary||'';const detail=s.profile_detail_summary||'';$('profileSummary').textContent=profile||'Profile appears here after each step.';$('profileDetailSummary').textContent=detail||'Projection timings appear here after each step.';$('copyProfile').disabled=!(profile||detail);
 const done=Number(s.completed)||0,total=Number(s.total)||200,pct=s.state==='completed'?100:Math.min(100,done/Math.max(1,total)*100);
 $('fill').style.width=pct+'%';$('percent').textContent=Math.round(pct)+'%';
 $('blocks').textContent=done+' / '+total+' transformer blocks';$('run').disabled=active;$('cancel').disabled=!active;
 if(s.result){$('videoPanel').hidden=false;if(!$('video').src){$('video').src='/api/video?run='+Date.now();$('video').load();}}
}
async function refresh(){try{const r=await fetch('/api/state',{cache:'no-store'});const s=await r.json();render(s);if(!s.worker_active&&!['queued','running','cancelling'].includes(s.state)&&poll){clearInterval(poll);poll=null;}}catch(e){$('stage').textContent='Status connection lost: '+e.message;}}
$('run').onclick=async()=>{
 const seed=Number($('seed').value),budget=Number($('budget').value);
 const cudaRowTile=Number($('cudaRowTile').value);
 const turboPath=$('turboPath').value.trim(),mysticPath=$('mysticPath').value.trim();
 const turboStrength=Number($('turboStrength').value),mysticStrength=Number($('mysticStrength').value);
 if(!Number.isInteger(seed)||seed< -1){$('stage').textContent='Seed must be -1 or a non-negative whole number.';return;}
 if(![0.15,0.20,0.25,0.30,0.40,0.50,1].includes(budget))return;
 if(![128,256,512,1024].includes(cudaRowTile)){ $('stage').textContent='Select a supported CUDA row tile.';return; }
 if(!Number.isFinite(turboStrength)||turboStrength<0||!Number.isFinite(mysticStrength)||mysticStrength<0){$('stage').textContent='LoRA strengths must be non-negative numbers.';return;}
 $('videoPanel').hidden=true;$('video').removeAttribute('src');$('video').load();
 try{const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:$('prompt').value,seed,budget,cudaRowTile,turboPath,turboStrength,mysticPath,mysticStrength})});const d=await r.json();if(!r.ok)throw Error(d.error||'Could not start test');await refresh();if(!poll)poll=setInterval(refresh,1000);}catch(e){$('stage').textContent='FAILED · '+e.message;}
};
$('cancel').onclick=async()=>{try{await fetch('/api/cancel',{method:'POST'});await refresh();}catch(e){}};
$('copyProfile').onclick=async()=>{const value=[$('profileSummary').textContent,$('profileDetailSummary').textContent].filter(v=>v&&!v.startsWith('Profile appears')&&!v.startsWith('Projection timings appear')).join('\n\n');if(value){try{await navigator.clipboard.writeText(value);$('copyProfile').textContent='COPIED';setTimeout(()=>$('copyProfile').textContent='COPY PROFILE',1200);}catch(e){$('stage').textContent='Clipboard unavailable: '+e.message;}}};
refresh();
</script></body></html>""".replace("__VIDEO_VAE__", str(SETTINGS.video_vae_path)).replace("__AUDIO_VAE__", str(SETTINGS.audio_vae_path)).replace("__MODEL__", str(Q4_MODEL_PATH))


def _run_test(prompt: str, seed: int, budget: float, cuda_row_tile: int,
              turbo_path: str, turbo_strength: float,
              mystic_path: str, mystic_strength: float) -> None:
    global _active_pipeline
    # Experimental optimization is isolated to this diagnostic app.
    h3_stream_linear.USE_TRITON_Q4K_FUSED = True
    started = time.perf_counter()
    pipeline = None
    actual_seed = secrets.randbelow(2**32) if seed == -1 else seed

    def on_progress(done: int, total: int) -> None:
        with _lock:
            _state.update(completed=int(done), total=int(total),
                          elapsed_seconds=time.perf_counter() - started)

    def on_stage(value: str) -> None:
        with _lock:
            _state.update(stage=str(value), elapsed_seconds=time.perf_counter() - started)

    try:
        parity = h3_stream_linear.test_q4k_fused_gemm()
        print(f"[H3 FUSED Q4_K] parity=PASS scaled_max_error={parity['scaled_max_error']:.3e}", flush=True)
        pipeline = H3Pipeline(
            model_path=Q4_MODEL_PATH,
            qwen_path=SETTINGS.qwen_model_path,
            clip_projection_path=SETTINGS.clip_projection_path,
            video_vae_path=SETTINGS.video_vae_path,
            audio_vae_path=SETTINGS.audio_vae_path,
            output_dir=SETTINGS.output_dir,
            qwen_gpu_layers=SETTINGS.qwen_gpu_layers,
        )
        with _lock:
            _active_pipeline = pipeline
            _state.update(state="running", stage="Checking Kitchen INT8 sparse backend",
                          completed=0, total=STEPS * 50, started=started,
                          elapsed_seconds=0.0, result=None, error=None, profile_summary="", profile_detail_summary="")
        pipeline.reset_cancel()
        preflight = smoke_test()
        if isinstance(preflight, dict) and preflight.get("passed") is False:
            raise RuntimeError("Kitchen INT8 sparse preflight failed.")

        on_stage("Loading Q4_K FL2VA checkpoint and encoding prompt")
        result = _generate_with_profile_capture(pipeline,
            prompt=prompt, width=WIDTH, height=HEIGHT, frames=FRAMES, fps=FPS,
            steps=STEPS, seed=actual_seed,
            video_shift=6.0 if turbo_path else 12.0, audio_shift=3.0,
            sampler=SAMPLER, lora_path=turbo_path or None,
            lora_strength=turbo_strength, mystic_lora_path=mystic_path or None,
            mystic_lora_strength=mystic_strength,
            sparse_video_budget=budget, sparse_video_budget_fixed=True,
            profile_transformer=True, cuda_row_tile=cuda_row_tile,
            use_triton_attention=False, trim_working_set=True,
            trim_interval_blocks=10, keep_hidden_on_cuda=False,
            progress_callback=on_progress, stage_callback=on_stage,
        )
        wall = time.perf_counter() - started
        lora_info = result.get("lora")
        adapters = lora_info.get("adapters", {}) if isinstance(lora_info, dict) else {}
        report = {
            "status": "PASS", "model": str(Q4_MODEL_PATH), "format": "Q4_K",
            "test": {"mode": "T2V", "pipeline": "FL2VA", "width": WIDTH,
                     "height": HEIGHT, "frames": FRAMES, "fps": FPS,
                     "steps": STEPS, "sampler": SAMPLER, "seed": actual_seed},
            "cuda_row_tile": cuda_row_tile,
            "attention": {"backend": "Kitchen INT8 64Q x 32KV",
                          "budget_fixed_all_steps": budget,
                          "step_budgets": [budget] * STEPS},
            "video_vae": str(SETTINGS.video_vae_path),
            "audio_vae": str(SETTINGS.audio_vae_path),
            "turbo_lora": adapters.get("turbo") if adapters else (lora_info if turbo_path else None),
            "mystic_v5_lora": adapters.get("mystic_v5") if adapters else (lora_info if mystic_path else None),
            "sampler_seconds": result.get("elapsed_seconds"),
            "wall_seconds": round(wall, 2),
            "stream_memory": result.get("stream_memory"),
            "memory": result.get("memory"),
            "video": result.get("video_path"), "audio": result.get("audio_path"),
        }
        with _lock:
            _state.update(state="completed", stage=f"Fixed {budget * 100:g}% budget · 4-step T2V completed",
                          completed=STEPS * 50, total=STEPS * 50,
                          elapsed_seconds=wall, result=report)
    except Exception as exc:
        with _lock:
            cancelled = type(exc).__name__ == "GenerationCancelled"
            _state.update(state="cancelled" if cancelled else "error",
                          stage="Test cancelled" if cancelled else "Test failed",
                          error=f"{type(exc).__name__}: {exc}",
                          elapsed_seconds=time.perf_counter() - started)
    finally:
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                pass
        with _lock:
            _active_pipeline = None
            _state["worker_active"] = False


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.post("/api/run")
def api_run():
    with _lock:
        if _state["worker_active"] or _state["state"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A Q4_K test is already running."}), 409
    if not Q4_MODEL_PATH.is_file():
        return jsonify({"error": f"Q4_K model not found: {Q4_MODEL_PATH}"}), 400
    data = request.get_json(silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Enter a prompt."}), 400
    raw_seed = data.get("seed", 42)
    try:
        seed = int(raw_seed)
        if isinstance(raw_seed, bool) or float(raw_seed) != seed:
            raise ValueError("Seed must be a whole number.")
        budget = float(data.get("budget", 0.15))
        raw_cuda_row_tile = data.get("cudaRowTile", DEFAULT_CUDA_ROW_TILE)
        cuda_row_tile = int(raw_cuda_row_tile)
        if isinstance(raw_cuda_row_tile, bool) or float(raw_cuda_row_tile) != cuda_row_tile:
            raise ValueError("CUDA row tile must be a whole number.")
        turbo_strength = float(data.get("turboStrength", 1.0))
        mystic_strength = float(data.get("mysticStrength", 0.9))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Seed, attention budget and LoRA strengths must be valid numbers; seed must be a whole number."}), 400
    if seed < -1:
        return jsonify({"error": "Seed must be -1 or a non-negative whole number."}), 400
    if budget not in BUDGETS:
        return jsonify({"error": "Unsupported fixed sparse-attention budget."}), 400
    if cuda_row_tile not in CUDA_ROW_TILE_OPTIONS:
        return jsonify({"error": f"CUDA row tile must be one of {CUDA_ROW_TILE_OPTIONS}."}), 400
    if not math.isfinite(turbo_strength) or turbo_strength < 0 or not math.isfinite(mystic_strength) or mystic_strength < 0:
        return jsonify({"error": "LoRA strengths must be finite and non-negative."}), 400
    turbo_path = str(data.get("turboPath", "")).strip()
    mystic_path = str(data.get("mysticPath", "")).strip()
    if turbo_path and not Path(turbo_path).expanduser().is_file():
        return jsonify({"error": f"FL2VA Turbo LoRA not found: {turbo_path}"}), 400
    if mystic_path and not Path(mystic_path).expanduser().is_file():
        return jsonify({"error": f"Mystic-V5 LoRA not found: {mystic_path}"}), 400

    with _lock:
        _state.update(state="queued", worker_active=True, stage="Queued",
                      completed=0, total=STEPS * 50, started=None,
                      elapsed_seconds=0.0, result=None, error=None)
    try:
        threading.Thread(target=_run_test,
                         args=(prompt, seed, budget, cuda_row_tile, turbo_path, turbo_strength,
                               mystic_path, mystic_strength),
                         daemon=True, name="h3-fixed-sparse-test").start()
    except Exception:
        with _lock:
            _state.update(worker_active=False, state="error", error="Could not start test worker.")
        raise
    return jsonify({"state": "queued"}), 202


@app.get("/api/state")
def api_state():
    with _lock:
        state = dict(_state)
        state.pop("started", None)
        if state["state"] in {"running", "cancelling"} and _state["started"] is not None:
            state["elapsed_seconds"] = time.perf_counter() - _state["started"]
        return jsonify(state)


@app.post("/api/cancel")
def cancel():
    with _lock:
        pipeline = _active_pipeline
        if pipeline is None:
            return jsonify({"accepted": False, "error": "No active test."}), 409
        _state["state"] = "cancelling"
    pipeline.cancel()
    return jsonify({"accepted": True})


@app.get("/api/video")
def video_file():
    with _lock:
        result = _state.get("result")
        path = result.get("video") if result else None
    if not path or not Path(path).is_file():
        return jsonify({"error": "No test video is available."}), 404
    return send_file(path, mimetype="video/mp4")


if __name__ == "__main__":
    if "Q3_K" not in SETTINGS.model_path.name:
        raise RuntimeError("SETTINGS.model_path must identify the Q3_K FL2VA checkpoint.")
    print(f"H3 fixed sparse Q4_K T2V test: http://127.0.0.1:{PORT}", flush=True)
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
