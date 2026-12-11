"""Launch the isolated MiniMax-H3 prototype beta app.

Run from the repository root:
    python proto_beta_app.py

Uses the existing test UI and pipeline without editing them. Only the sparse
attention function is replaced in this process before the UI starts.
"""
from __future__ import annotations

import os
import re
import uuid
import threading
from pathlib import Path

from PIL import Image
from flask import jsonify, request

import test_app
import engine.h3_sparse_native.attention as attention
from exp_vdn_sparse_attention import sparse_video_attention, smoke_test

WINDOW_RADIUS = 1
EXPERIMENT_STEPS = 4
DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FRAMES = 576, 288, 90
if WINDOW_RADIUS < 0 or EXPERIMENT_STEPS < 1:
    raise ValueError("Window radius must be non-negative and steps must be positive.")
test_app.STEPS = EXPERIMENT_STEPS

# H3 video patch tokens: 4x4 patches over the VAE latent grid (32px per input pixel-grid step).
# The test app's fixed canvas is read from its own constants, not duplicated.
if test_app.WIDTH % 32 or test_app.HEIGHT % 32:
    raise RuntimeError("Experimental frame routing requires dimensions divisible by 16.")
TOKENS_PER_FRAME = (DEFAULT_WIDTH // 32) * (DEFAULT_HEIGHT // 32)
_worker_context = threading.local()


def _tokens_per_frame(width, height):
    if width % 32 or height % 32:
        raise ValueError("Width and height must be multiples of 32.")
    return (width // 32) * (height // 32)


def _experimental_attention(q, k, v, *, video_start, video_budget):
    tpf = getattr(_worker_context, "tokens_per_frame", TOKENS_PER_FRAME)
    return sparse_video_attention(q, k, v, video_start=video_start,
        video_budget=video_budget, tokens_per_frame=tpf, window_radius=WINDOW_RADIUS)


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
            report["attention"]["tokens_per_frame"] = getattr(_worker_context, "tokens_per_frame", TOKENS_PER_FRAME)
            test_app._state["stage"] = f"Experimental {getattr(_worker_context, 'steps', EXPERIMENT_STEPS)}-step route test completed"


test_app._run_test = _run_test_with_experimental_report
test_app.PAGE = test_app.PAGE.replace(
    "MiniMax H3 · Q4_K Fixed Sparse Test",
    "MiniMax MiniMax H3 Studio · Proto Beta",
).replace(
    "H3 · Fixed Sparse Q4_K Test",
    "MINIMAX H3 STUDIO · PROTO BETA",
).replace(
    "T2V only · 480",
    "T2V / I2V · configurable canvas, frames and steps",
).replace(
    '<label for="seed">SEED (-1 = RANDOM)</label>',
    '<div class="section-head">FIRST FRAME · I2V <span style="font-weight:500;letter-spacing:0;color:#8799af">Optional · PNG / JPG / WEBP</span></div><input id="i2vImage" type="file" accept="image/png,image/jpeg,image/webp" hidden><div id="imageDrop" class="image-drop"><div id="imageEmpty"><div class="upload-mark">＋</div><b>Choose a first-frame image</b><small>Click to browse · restored after refresh</small></div><div id="imagePreviewWrap" hidden><img id="imagePreview" alt="I2V first frame"><button type="button" id="removeImage" class="icon-button" title="Remove image" aria-label="Remove image">×</button></div></div>\n  <div class="section-head">GENERATION SETTINGS</div><div class="row three"><div><label for="width">WIDTH</label><input id="width" type="number" min="256" max="1024" step="32" value="480"></div><div><label for="height">HEIGHT</label><input id="height" type="number" min="256" max="1024" step="32" value="480"></div><div><label for="frames">FRAMES</label><input id="frames" type="number" min="5" max="243" step="17" value="39"><small class="field-hint">Auto-snaps up to H3-valid counts: 5 + 17 × n</small></div></div><div class="row"><div><label for="steps">DENOISING STEPS</label><input id="steps" type="number" min="1" value="4"></div></div>\n  <label for="seed">SEED (-1 = RANDOM)</label>',
).replace(
    "Euler · 4 steps",
    f"Euler · {EXPERIMENT_STEPS} steps",
)

# Remove the redundant checkpoint / generation / VAE summary cards above PROMPT.
test_app.PAGE = re.sub(r'\s*<div class="metricgrid">.*?</div>\s*(?=<label for="prompt">)', "", test_app.PAGE, count=1, flags=re.S)

test_app.PAGE = test_app.PAGE.replace(
    "const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:$('prompt').value,seed,budget,cudaRowTile,turboPath,turboStrength,mysticPath,mysticStrength})});",
    "const body=new FormData();for(const [k,v] of Object.entries({prompt:$('prompt').value,seed,budget,cudaRowTile,turboPath,turboStrength,mysticPath,mysticStrength,width:Number($('width').value),height:Number($('height').value),frames:Number($('frames').value),steps:Number($('steps').value)}))body.append(k,String(v));if(window.__h3ChosenImage){const ext=({ 'image/png':'.png','image/jpeg':'.jpg','image/webp':'.webp'})[window.__h3ChosenImage.type]||'.png';body.append('image',window.__h3ChosenImage,'first-frame'+ext);}const r=await fetch('/api/run',{method:'POST',body});"
)

test_app.PAGE = test_app.PAGE.replace('<option value="0.15" selected>15% sparse</option>', '<option value="0.15">15% sparse</option>').replace('<option value="0.30">30% sparse</option>', '<option value="0.30" selected>30% sparse</option>');

test_app.PAGE = test_app.PAGE.replace("<b>480 × 480</b>", "<b>Configurable</b>").replace("<b>39 · 24 FPS</b>", "<b>User defined · 24 FPS</b>").replace("<b>Euler · 4 steps</b>", "<b>Euler · User defined</b>");

test_app.PAGE = test_app.PAGE.replace("</style>", ".field-hint{display:block;margin-top:5px;color:#8799af;font-size:10px;line-height:1.4}#imagePreviewWrap[hidden]{display:none!important}.section-head{margin:18px 0 6px;padding-top:12px;border-top:1px solid #304054;color:#cbd8e8;font-size:10px;font-weight:900;letter-spacing:1px}.row.three{grid-template-columns:repeat(3,minmax(0,1fr))}.image-drop{min-height:122px;border:1px dashed #526982;border-radius:12px;background:#0d151f;display:flex;align-items:center;justify-content:center;padding:12px;cursor:pointer;text-align:center;color:#cbd8e8}.upload-mark{margin:0 auto 7px;width:32px;height:32px;border-radius:10px;background:#20364f;color:#a9cbff;font-size:23px;line-height:30px}.image-drop small{display:block;color:#8799af;font-size:11px;margin-top:5px}#imagePreviewWrap{display:flex;align-items:center;gap:12px}#imagePreviewWrap img{width:auto;max-width:180px;height:112px;object-fit:contain;display:block;border-radius:9px;border:1px solid #344a63}.icon-button{width:36px;height:36px;padding:0;border-radius:50%;background:#42232d;color:#ffc0c9;font-size:24px;line-height:1;border:1px solid #77404e;cursor:pointer}@media(max-width:800px){.row.three{grid-template-columns:repeat(3,minmax(0,1fr))}}</style>");
test_app.PAGE = test_app.PAGE.replace("</script>", "\n".join([
"const prefIds=['prompt','width','height','frames','steps','seed','videoShift','audioShift','budget','cudaRowTile','turboPath','turboStrength','mysticPath','mysticStrength'];",
"const prefKey='h3.exp.vdn.preferences.v2',dbName='h3-exp-vdn-assets',storeName='images',imageKey='first-frame';",
"function savePrefs(){const p={};prefIds.forEach(id=>p[id]=$(id).value);try{localStorage.setItem(prefKey,JSON.stringify(p));}catch(e){}}",
"function restorePrefs(){try{const p=JSON.parse(localStorage.getItem(prefKey)||'{}');prefIds.forEach(id=>{if(p[id]!==undefined)$(id).value=p[id];});}catch(e){}}",
"function openDb(){return new Promise((ok,no)=>{const r=indexedDB.open(dbName,1);r.onupgradeneeded=()=>r.result.createObjectStore(storeName);r.onsuccess=()=>ok(r.result);r.onerror=()=>no(r.error);});}",
"async function saveBlob(b){const d=await openDb();await new Promise((ok,no)=>{const t=d.transaction(storeName,'readwrite');t.objectStore(storeName).put(b,imageKey);t.oncomplete=ok;t.onerror=()=>no(t.error);});d.close();}",
"async function readBlob(){const d=await openDb();const b=await new Promise((ok,no)=>{const r=d.transaction(storeName).objectStore(storeName).get(imageKey);r.onsuccess=()=>ok(r.result||null);r.onerror=()=>no(r.error);});d.close();return b;}",
"async function deleteBlob(){const d=await openDb();await new Promise((ok,no)=>{const t=d.transaction(storeName,'readwrite');t.objectStore(storeName).delete(imageKey);t.oncomplete=ok;t.onerror=()=>no(t.error);});d.close();}",
"function showBlob(b){if(!b)return;window.__h3ChosenImage=b;const old=$('imagePreview').src;if(old.startsWith('blob:'))URL.revokeObjectURL(old);$('imagePreview').src=URL.createObjectURL(b);$('imageEmpty').hidden=true;$('imagePreviewWrap').hidden=false;}",
"restorePrefs();prefIds.forEach(id=>$(id).addEventListener('input',savePrefs));",
"function snapH3Frames(n){n=Math.max(5,Math.ceil(Number(n)||5));return 5+17*Math.ceil((n-5)/17);}",
"$('frames').addEventListener('change',()=>{const n=snapH3Frames($('frames').value);$('frames').value=n;savePrefs();});",
"$('imageDrop').addEventListener('click',e=>{if(!e.target.closest('#removeImage'))$('i2vImage').click();});",
"$('i2vImage').addEventListener('change',async()=>{const f=$('i2vImage').files[0];if(!f)return;if(!['image/png','image/jpeg','image/webp'].includes(f.type)||f.size>20*1024*1024){$('stage').textContent='Use PNG/JPG/WEBP up to 20 MB.';$('i2vImage').value='';return;}showBlob(f);try{await saveBlob(f);}catch(e){$('stage').textContent='Could not save image in browser storage: '+e.message;}});",
"$('removeImage').addEventListener('click',async()=>{window.__h3ChosenImage=null;$('i2vImage').value='';$('imagePreviewWrap').hidden=true;$('imageEmpty').hidden=false;$('imagePreview').removeAttribute('src');try{await deleteBlob();}catch(e){}});",
"(async()=>{try{const b=await readBlob();if(b)showBlob(b);}catch(e){}})();",
"</script>"
]));


# Prototype styling: retain the dark layout and use a vivid pink live progress bar.
test_app.PAGE = test_app.PAGE.replace(
    "background:linear-gradient(90deg,#548de7,#8bb6ff)",
    "background:linear-gradient(90deg,#ff4fa3,#ff8ac4);box-shadow:0 0 14px rgba(255,79,163,.38)",
)
test_app.PAGE = test_app.PAGE.replace(
    '<span>Elapsed <b id="elapsed">00:00:00</b></span>',
    '<span>Elapsed <b id="elapsed">00:00:00</b> &nbsp;·&nbsp; ETA <b id="eta">—</b></span>',
)
test_app.PAGE = test_app.PAGE.replace(
    "$('state').textContent=(s.state||'idle').toUpperCase();$('elapsed').textContent=clock(s.elapsed_seconds);",
    "$('state').textContent=(s.state||'idle').toUpperCase();$('elapsed').textContent=clock(s.elapsed_seconds);\n const doneNow=Number(s.completed)||0,totalNow=Number(s.total)||0,elapsedNow=Number(s.elapsed_seconds)||0;\n const remaining=(doneNow>0&&totalNow>doneNow)?elapsedNow*(totalNow-doneNow)/doneNow:null;\n $('eta').textContent=s.state==='completed'?'Complete':(s.state==='error'||s.state==='cancelled'?'—':(remaining!==null&&Number.isFinite(remaining)?clock(remaining):'Calculating…'));",
)

test_app.PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MiniMax H3 Studio · Proto Beta</title>
<style>
:root{--bg:#090d14;--side:#0d131d;--panel:#111a27;--line:#202d3d;--muted:#8291a5;--text:#edf2fa;--pink:#ff4fa3;--pink2:#ff8ac4}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px Inter,Segoe UI,Arial,sans-serif}button,input,select,textarea{font:inherit}.app{min-height:100vh;display:grid;grid-template-columns:226px minmax(480px,1fr)}.sidebar{background:var(--side);border-right:1px solid var(--line);padding:25px 16px;display:flex;flex-direction:column;gap:28px}.brand{display:flex;align-items:center;gap:11px;padding:0 8px}.brandmark{width:34px;height:34px;border-radius:11px;background:linear-gradient(145deg,#ff4fa3,#a63b87);display:grid;place-items:center;font-weight:900;color:white}.brand strong{display:block;font-size:13px;letter-spacing:1.4px}.brand small{display:block;color:var(--muted);font-size:10px;margin-top:4px;letter-spacing:1px}.navlabel{padding:0 10px;color:#64748a;font-size:9px;font-weight:900;letter-spacing:1.5px;margin-bottom:8px}.nav{display:grid;gap:5px}.nav a{color:#9aa9bd;text-decoration:none;padding:11px 12px;border-radius:9px;display:flex;gap:12px;align-items:center;font-size:12px}.nav a.active{background:#251a2b;color:#ff9bca;border:1px solid #54304a}.nav .ico{width:17px;text-align:center;font-size:15px}.sidebottom{margin-top:auto;border:1px solid var(--line);background:#101925;border-radius:12px;padding:13px}.gpu{display:flex;align-items:center;gap:8px;font-size:11px;font-weight:700}.dot{width:7px;height:7px;background:#4bd49a;border-radius:50%;box-shadow:0 0 10px #4bd49a88}.sidebottom small{display:block;color:var(--muted);font-size:10px;margin:8px 0 0 15px}
.workspace{min-width:0;padding:28px clamp(20px,3vw,42px) 36px;max-width:1600px;width:100%;margin:auto}.top{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:25px;gap:18px}.eyebrow{color:#ff83bb;font-size:10px;font-weight:900;letter-spacing:1.7px}.top h1{font-size:25px;letter-spacing:-.6px;margin:7px 0 5px}.sub{color:var(--muted);font-size:12px}.topright{display:flex;gap:8px;align-items:center}.pill{border:1px solid var(--line);background:#101925;border-radius:99px;padding:8px 11px;color:#aab8cb;font-size:10px}.pill b{color:#ff9ac8}
.layout{display:grid;grid-template-columns:minmax(340px,1.04fr) minmax(340px,.96fr);gap:16px;align-items:start}.card{background:var(--panel);border:1px solid var(--line);border-radius:15px;padding:19px;min-width:0}.cardhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:17px}.cardhead h2{font-size:12px;letter-spacing:1px;margin:0}.muted{color:var(--muted);font-size:10px}.mode{display:flex;background:#0b121c;border:1px solid var(--line);padding:4px;border-radius:10px;gap:4px}.mode button{background:transparent;border:0;color:#8b9bb0;border-radius:7px;padding:8px 17px;font-size:11px;cursor:pointer}.mode button.active{background:#332033;color:#ff9bca;box-shadow:inset 0 0 0 1px #70405f}
label{display:block;color:#9cabc0;font-size:9px;font-weight:900;letter-spacing:1.15px;margin:16px 0 7px}input,select,textarea{width:100%;background:#0b121c;border:1px solid #29384a;border-radius:9px;color:var(--text);padding:11px 12px;outline:none}input:focus,select:focus,textarea:focus{border-color:#a64b7d;box-shadow:0 0 0 3px #ff4fa315}textarea{resize:vertical;min-height:112px;line-height:1.55}.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px}.hint{font-size:10px;color:#718198;margin-top:6px;line-height:1.45}.upload{border:1px dashed #40516a;background:#0d1520;border-radius:11px;min-height:105px;display:grid;place-items:center;text-align:center;cursor:pointer;padding:12px;color:#b9c6d7}.upload strong{display:block;font-size:11px}.upload small{display:block;color:#77879c;font-size:10px;margin-top:5px}.endpoint-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.endpoint-card{min-width:0}.endpoint-card label{min-height:22px;line-height:1.35}.image-thumb{display:flex;align-items:center;gap:12px;width:100%;text-align:left}.image-thumb[hidden]{display:none!important}.image-thumb img{width:112px;height:76px;object-fit:cover;border-radius:8px;border:1px solid #394b62;background:#080d14}.image-thumb-info{min-width:0;flex:1}.image-thumb-info strong{display:block;color:#e8eef7;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.image-thumb-info small{display:block;color:#8494a9;font-size:10px;margin-top:5px}.remove-image{flex:0 0 30px;width:30px;height:30px;border:1px solid #71334f;border-radius:8px;background:#351c29;color:#ff9fc9;font-size:19px;line-height:1;cursor:pointer}.remove-image:hover{background:#54263c}.advanced{border-top:1px solid var(--line);margin-top:18px;padding-top:3px}.actions{display:flex;gap:9px;margin-top:19px;flex-wrap:wrap}.primary{background:linear-gradient(110deg,#f04496,#ff6db1);color:#240d1c;border:0;border-radius:9px;padding:12px 19px;font-size:11px;font-weight:900;cursor:pointer;box-shadow:0 5px 20px #ff4fa329}.secondary{background:#182333;color:#c1ccda;border:1px solid #344358;border-radius:9px;padding:11px 14px;font-size:11px;cursor:pointer}.cancel{background:#351c29;color:#ff9fc9;border:1px solid #71334f}.primary:disabled,.secondary:disabled{opacity:.4;cursor:not-allowed}
.rightcol{display:grid;gap:16px}.activity .statehead{display:flex;justify-content:space-between;align-items:center;gap:10px}.state{display:flex;align-items:center;gap:8px;font-size:11px;font-weight:900;letter-spacing:.6px}.state .dot{background:var(--pink);box-shadow:0 0 12px #ff4fa388}.times{display:flex;gap:18px;color:#91a0b4;font-size:10px}.times b{display:block;color:#f1f4fa;font-size:13px;margin-top:4px;font-variant-numeric:tabular-nums}.track{height:8px;background:#080d14;border-radius:99px;overflow:hidden;margin:17px 0 9px;border:1px solid #202b39}.fill{height:100%;width:0;background:linear-gradient(90deg,var(--pink),var(--pink2));box-shadow:0 0 15px #ff4fa377;transition:width .25s}.progressmeta{display:flex;justify-content:space-between;color:#8998ac;font-size:10px}.stage{margin-top:13px;color:#d8e1ee;font-size:11px;min-height:17px}.preview{min-height:245px;background:#080d14;border:1px solid #263548;border-radius:11px;display:grid;place-items:center;overflow:hidden}.preview video{width:100%;max-height:440px;background:#000}.placeholder{text-align:center;color:#65758b;padding:35px}.playmark{width:43px;height:43px;border:1px solid #394a60;border-radius:50%;display:grid;place-items:center;margin:0 auto 13px;color:#ff86bd;font-size:16px}.placeholder strong{display:block;color:#aab8ca;font-size:11px}.placeholder small{display:block;font-size:10px;margin-top:6px}.resultmeta{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}.resultmeta h2{font-size:12px;margin:0;letter-spacing:1px}
@media(max-width:1050px){.app{grid-template-columns:190px minmax(0,1fr)}.layout{grid-template-columns:1fr}.rightcol{grid-template-columns:1fr 1fr;align-items:start}}@media(max-width:720px){.app{grid-template-columns:1fr}.sidebar{display:none}.workspace{padding:20px 13px}.top{flex-direction:column}.rightcol{grid-template-columns:1fr}.grid3{grid-template-columns:repeat(3,minmax(0,1fr))}.endpoint-grid{grid-template-columns:1fr}}
</style></head><body><div class="app"><aside class="sidebar"><div class="brand"><div class="brandmark">H3</div><div><strong>MINIMAX STUDIO</strong><small>LOW VRAM EDITION</small></div></div><div><div class="navlabel">WORKSPACE</div><nav class="nav"><a class="active" href="#"><span class="ico">✦</span>Create</a><a href="#generations"><span class="ico">◷</span>Generations</a></nav></div><div class="sidebottom"><div class="gpu"><span class="dot"></span> NVIDIA GPU · LOCAL</div><small>MiniMax H3 · Q4_K · FL2VA</small></div></aside>
<main class="workspace"><header class="top"><div><div class="eyebrow">VIDEO GENERATION WORKSPACE</div><h1>Create something remarkable.</h1><div class="sub">Generate video with MiniMax H3 FL2VA · Experimental frame-aware attention</div></div><div class="topright"><span class="pill">MODEL <b>Q4_K</b></span><span class="pill">BETA BUILD</span></div></header>
<div class="layout"><section class="card"><div class="cardhead"><h2>CREATE</h2><div class="mode"><button id="modeT2V" class="active" type="button">Text to Video</button><button id="modeI2V" type="button">Image to Video</button></div></div><label for="prompt">PROMPT</label><textarea id="prompt" placeholder="Describe the scene, motion, camera and sound...">A cinematic close-up of a musician playing piano in a warmly lit room, natural performance and synchronized sound.</textarea>
<div id="imageSection" hidden><div class="endpoint-grid">
<div class="endpoint-card"><label>FIRST FRAME IMAGE · REQUIRED FOR I2V</label><input id="i2vImage" type="file" accept="image/png,image/jpeg,image/webp" hidden><div id="imageDrop" class="upload"><div id="imageEmpty"><strong>＋ &nbsp; Choose first frame</strong><small>PNG, JPG or WEBP · up to 20 MB</small></div><div id="imageThumb" class="image-thumb" hidden><img id="imagePreview" alt="First frame preview"><div class="image-thumb-info"><strong id="imageName">First frame selected</strong><small id="imageDimensions">Ready for image-to-video</small></div><button id="removeImage" class="remove-image" type="button" title="Remove first frame" aria-label="Remove first frame">×</button></div></div></div>
<div class="endpoint-card"><label>LAST FRAME IMAGE · OPTIONAL</label><input id="lastI2vImage" type="file" accept="image/png,image/jpeg,image/webp" hidden><div id="lastImageDrop" class="upload"><div id="lastImageEmpty"><strong>＋ &nbsp; Choose last frame</strong><small>Optional endpoint · PNG, JPG or WEBP</small></div><div id="lastImageThumb" class="image-thumb" hidden><img id="lastImagePreview" alt="Last frame preview"><div class="image-thumb-info"><strong id="lastImageName">Last frame selected</strong><small id="lastImageDimensions">Conditions the final generated frame</small></div><button id="removeLastImage" class="remove-image" type="button" title="Remove last frame" aria-label="Remove last frame">×</button></div></div></div>
</div></div>
<div class="advanced"><div class="cardhead" style="margin:14px 0 0"><h2>GENERATION SETTINGS</h2><span class="muted">24 FPS · Euler</span></div><div class="grid3"><div><label for="width">WIDTH</label><input id="width" type="number" min="256" max="1024" step="32" value="480"></div><div><label for="height">HEIGHT</label><input id="height" type="number" min="256" max="1024" step="32" value="480"></div><div><label for="frames">FRAMES</label><input id="frames" type="number" min="5" max="243" step="17" value="39"></div></div><div class="hint" id="geometry">Tokens per frame: 225 · Duration: 1.63s</div><div class="grid2"><div><label for="steps">DENOISING STEPS</label><input id="steps" type="number" min="1" step="1" value="4"></div><div><label for="seed">SEED (-1 = RANDOM)</label><input id="seed" type="number" min="-1" step="1" value="42"></div></div><div class="grid2"><div><label for="videoShift">VIDEO SHIFT</label><input id="videoShift" type="number" min="0" step="0.1" value="12"><div class="hint">Default H3 video schedule shift</div></div><div><label for="audioShift">AUDIO SHIFT</label><input id="audioShift" type="number" min="0" step="0.1" value="3"><div class="hint">Default H3 audio schedule shift</div></div></div><div class="grid2"><div><label for="budget">SPARSE ATTENTION BUDGET</label><select id="budget"><option value="0.15">15%</option><option value="0.20">20%</option><option value="0.25">25%</option><option value="0.30" selected>30%</option><option value="0.40">40%</option><option value="0.50">50%</option><option value="1">Dense · 100%</option></select></div><div><label for="cudaRowTile">CUDA ROW TILE</label><select id="cudaRowTile"><option value="128">128</option><option value="256" selected>256 · Recommended</option><option value="512">512</option><option value="1024">1024</option></select></div></div><div id="advanced" class="grid2"><div><label for="turboPath">FL2VA TURBO LoRA · OPTIONAL</label><input id="turboPath" type="text" placeholder="Full .safetensors path"><label for="turboStrength">TURBO STRENGTH</label><input id="turboStrength" type="number" min="0" step=".05" value="1"></div><div><label for="mysticPath">MYSTIC-V5 LoRA · OPTIONAL</label><input id="mysticPath" type="text" placeholder="Full .safetensors path"><label for="mysticStrength">MYSTIC STRENGTH</label><input id="mysticStrength" type="number" min="0" step=".05" value=".9"></div></div></div>
<div class="actions"><button id="run" class="primary">✦ &nbsp; GENERATE VIDEO</button><button id="cancel" class="secondary cancel" disabled>CANCEL</button><button id="saveConfig" class="secondary">SAVE SETTINGS</button></div></section>
<div class="rightcol"><section class="card activity" id="generations"><div class="cardhead"><h2>LIVE ACTIVITY</h2><span class="pill">REAL-TIME</span></div><div class="statehead"><div class="state"><span class="dot"></span><span id="state">READY</span></div><div class="times"><div>ELAPSED<b id="elapsed">00:00:00</b></div><div>ETA<b id="eta">—</b></div></div></div><div class="track"><div id="fill" class="fill"></div></div><div class="progressmeta"><span id="blocks">0 / 200 blocks</span><span id="percent">0%</span></div><div id="stage" class="stage">Ready when you are.</div></section>
<section class="card"><div class="resultmeta"><h2>OUTPUT PREVIEW</h2><span class="muted" id="outputStatus">WAITING FOR GENERATION</span></div><div class="preview" id="videoPanel"><div class="placeholder" id="previewPlaceholder"><div class="playmark">▶</div><strong>Your generated video will appear here</strong><small>Preview stays visible alongside generation activity.</small></div><video id="video" controls playsinline hidden></video></div></section></div></div></main></div>
<script>
const $=id=>document.getElementById(id);let poll=null,mode='T2V',chosenImage=null,chosenLastImage=null,lastVideoRun=0;
const clock=s=>{s=Math.max(0,Math.floor(Number(s)||0));return [Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(v=>String(v).padStart(2,'0')).join(':')};
function geometry(){const w=Number($('width').value),h=Number($('height').value),f=Number($('frames').value);const prefix=w>0&&h>0&&w%32===0&&h%32===0?'Tokens per frame: '+((w/32)*(h/32))+' · ':'Width/height must be multiples of 32 · ';$('geometry').textContent=prefix+'Duration: '+(f/24).toFixed(2)+'s';}
function snapFrames(){let n=Math.max(5,Math.ceil(Number($('frames').value)||5));$('frames').value=5+17*Math.ceil((n-5)/17);geometry();}
['width','height','frames'].forEach(id=>$(id).addEventListener('input',geometry));$('frames').addEventListener('change',snapFrames);
function setMode(next){mode=next;$('modeT2V').classList.toggle('active',mode==='T2V');$('modeI2V').classList.toggle('active',mode==='I2V');$('imageSection').hidden=mode!=='I2V';}
$('modeT2V').onclick=()=>setMode('T2V');$('modeI2V').onclick=()=>setMode('I2V');
function bindEndpointImage(prefix){const isLast=prefix==='last',cap=isLast?'Last':'First',input=$(isLast?'lastI2vImage':'i2vImage'),drop=$(isLast?'lastImageDrop':'imageDrop'),empty=$(isLast?'lastImageEmpty':'imageEmpty'),thumb=$(isLast?'lastImageThumb':'imageThumb'),preview=$(isLast?'lastImagePreview':'imagePreview'),name=$(isLast?'lastImageName':'imageName'),dims=$(isLast?'lastImageDimensions':'imageDimensions'),remove=$(isLast?'removeLastImage':'removeImage');function getFile(){return isLast?chosenLastImage:chosenImage;}function setFile(file){if(isLast)chosenLastImage=file;else chosenImage=file;}drop.onclick=e=>{if(e.target.closest('button'))return;if(!getFile())input.click();};function clear(){setFile(null);input.value='';if(preview.src.startsWith('blob:'))URL.revokeObjectURL(preview.src);preview.removeAttribute('src');thumb.hidden=true;empty.hidden=false;}remove.onclick=e=>{e.preventDefault();e.stopPropagation();clear();$('stage').textContent=cap+'-frame image removed.';};input.onchange=()=>{const file=input.files[0];if(!file)return;if(!['image/png','image/jpeg','image/webp'].includes(file.type)||file.size>20*1024*1024){$('stage').textContent='Choose PNG/JPG/WEBP up to 20 MB.';input.value='';return;}setFile(file);if(preview.src.startsWith('blob:'))URL.revokeObjectURL(preview.src);preview.src=URL.createObjectURL(file);name.textContent=file.name;dims.textContent=(file.size/1024/1024).toFixed(2)+' MB · Ready';empty.hidden=true;thumb.hidden=false;};}
bindEndpointImage('first',false);bindEndpointImage('last',true);
const prefIds=['prompt','width','height','frames','steps','seed','budget','cudaRowTile','turboPath','turboStrength','mysticPath','mysticStrength'];
function savePrefs(){const p={mode};prefIds.forEach(id=>p[id]=$(id).value);try{localStorage.setItem('h3.proto.beta.settings.v1',JSON.stringify(p));$('stage').textContent='Settings saved in this browser.';}catch(e){$('stage').textContent='Could not save settings: '+e.message;}}
function restorePrefs(){try{const p=JSON.parse(localStorage.getItem('h3.proto.beta.settings.v1')||'{}');prefIds.forEach(id=>{if(p[id]!==undefined)$(id).value=p[id];});if(p.mode)setMode(p.mode);}catch(e){}geometry();}
$('saveConfig').onclick=savePrefs;restorePrefs();
function render(s){const active=!!s.worker_active||['queued','running','cancelling'].includes(s.state);$('state').textContent=(s.state||'idle').toUpperCase();$('elapsed').textContent=clock(s.elapsed_seconds);const done=Number(s.completed)||0,total=Number(s.total)||0,elapsed=Number(s.elapsed_seconds)||0;const remain=done>0&&total>done?elapsed*(total-done)/done:null;const transformerDone=total>0&&done>=total;const pct=s.state==='completed'||transformerDone?100:Math.min(100,total?done/total*100:0);$('eta').textContent=s.state==='completed'?'Complete':(['error','cancelled'].includes(s.state)?'—':transformerDone?'Finishing…':remain!==null?clock(remain):active?'Calculating…':'—');$('fill').style.width=pct+'%';$('percent').textContent=Math.round(pct)+'%';$('blocks').textContent=done+' / '+(total||'—')+' transformer blocks';$('stage').textContent=s.error?'FAILED · '+s.error:(s.stage||'');$('run').disabled=active;$('cancel').disabled=!active;$('outputStatus').textContent=s.result?'GENERATION COMPLETE':active?'GENERATING':'WAITING FOR GENERATION';if(s.result&&s.result.video&&lastVideoRun!==s.result.video){lastVideoRun=s.result.video;$('previewPlaceholder').hidden=true;$('video').hidden=false;$('video').src='/api/video?run='+Date.now();$('video').load();}}
async function refresh(){try{const r=await fetch('/api/state',{cache:'no-store'});const s=await r.json();render(s);if(!s.worker_active&&!['queued','running','cancelling'].includes(s.state)&&poll){clearInterval(poll);poll=null;}}catch(e){$('stage').textContent='Status connection lost: '+e.message;}}
$('run').onclick=async()=>{const seed=Number($('seed').value),budget=Number($('budget').value),cudaRowTile=Number($('cudaRowTile').value),width=Number($('width').value),height=Number($('height').value),frames=Number($('frames').value),steps=Number($('steps').value),videoShift=Number($('videoShift').value),audioShift=Number($('audioShift').value),turboStrength=Number($('turboStrength').value),mysticStrength=Number($('mysticStrength').value);if(!$('prompt').value.trim()){$('stage').textContent='Enter a prompt.';return;}if(!Number.isInteger(seed)||seed< -1){$('stage').textContent='Seed must be -1 or a non-negative whole number.';return;}if(width%32||height%32||width<256||height<256||width>1024||height>1024){$('stage').textContent='Width and height must be 256–1024 and multiples of 32.';return;}if(!Number.isInteger(steps)||steps<1){$('stage').textContent='Steps must be at least 1.';return;}if(mode==='I2V'&&!chosenImage){$('stage').textContent='Choose a first-frame image for Image to Video.';return;}if(!Number.isFinite(videoShift)||videoShift<0||!Number.isFinite(audioShift)||audioShift<0){$('stage').textContent='Video and audio shifts must be finite, non-negative numbers.';return;}if(!Number.isFinite(turboStrength)||turboStrength<0||!Number.isFinite(mysticStrength)||mysticStrength<0){$('stage').textContent='LoRA strengths must be non-negative.';return;}const body=new FormData();const vals={prompt:$('prompt').value,seed,budget,cudaRowTile,turboPath:$('turboPath').value.trim(),turboStrength,mysticPath:$('mysticPath').value.trim(),mysticStrength,width,height,frames,steps,videoShift,audioShift};Object.entries(vals).forEach(([k,v])=>body.append(k,String(v)));if(mode==='I2V'&&chosenImage)body.append('image',chosenImage,chosenImage.name);if(mode==='I2V'&&chosenLastImage)body.append('last_image',chosenLastImage,chosenLastImage.name);$('video').pause();$('video').removeAttribute('src');$('video').hidden=true;$('previewPlaceholder').hidden=false;lastVideoRun=0;try{const r=await fetch('/api/run',{method:'POST',body});const d=await r.json();if(!r.ok)throw Error(d.error||'Could not start generation');$('stage').textContent=mode+' request queued.';await refresh();if(!poll)poll=setInterval(refresh,1000);}catch(e){$('stage').textContent='FAILED · '+e.message;}};
$('cancel').onclick=async()=>{try{const r=await fetch('/api/cancel',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error||'Cancel failed');$('stage').textContent='Cancellation requested…';}catch(e){$('stage').textContent=e.message;}};

geometry();refresh();
</script></body></html>"""

# Dedicated, isolated Majestic V3.2 B inference test. The schema router
# automatically selects MajesticV32LoRA for this checkpoint.
MAJESTIC_TEST_PATH = r"C:\Users\User\PycharmProjects\pythonProject\models\loras\Majestic_V3.2_B.safetensors"
test_app.PAGE = test_app.PAGE.replace(
    'id="width" type="number" min="256" max="1024" step="32" value="480"',
    'id="width" type="number" min="256" max="1024" step="32" value="576"',
).replace(
    'id="height" type="number" min="256" max="1024" step="32" value="480"',
    'id="height" type="number" min="256" max="1024" step="32" value="288"',
).replace(
    'id="frames" type="number" min="5" max="243" step="17" value="39"',
    'id="frames" type="number" min="5" max="243" step="17" value="90"',
).replace(
    'id="videoShift" type="number" min="0" step="0.1" value="12"',
    'id="videoShift" type="number" min="0" step="0.1" value="6"',
).replace(
    '<label for="turboPath">FL2VA TURBO LoRA · OPTIONAL</label><input id="turboPath" type="text" placeholder="Full .safetensors path">',
    '<label for="turboPath">MAJESTIC V3.2 B LoRA · ISOLATED TEST</label><input id="turboPath" type="text" placeholder="Majestic_V3.2_B.safetensors">',
).replace(
    '<label for="turboStrength">TURBO STRENGTH</label>',
    '<label for="turboStrength">MAJESTIC STRENGTH</label>',
).replace(
    "restorePrefs();",
    "restorePrefs();\nif(!$('turboPath').value.trim())$('turboPath').value=MAJESTIC_TEST_PATH;\n$('mysticPath').value='';$('mysticPath').disabled=true;$('mysticStrength').disabled=true;"
);

test_app.PORT = 7876
test_app.app.config["MAX_CONTENT_LENGTH"] = 41 * 1024 * 1024

# Inject the optional uploaded image into the existing pipeline call only for
# this worker thread. The original T2V worker, pipeline, and production files
# remain unchanged.
_original_generate_capture = test_app._generate_with_profile_capture

def _generate_with_optional_i2v(pipeline, **kwargs):
    image_path = getattr(_worker_context, "image_path", None)
    last_image_path = getattr(_worker_context, "last_image_path", None)
    kwargs.update(width=getattr(_worker_context, "width", DEFAULT_WIDTH),
        height=getattr(_worker_context, "height", DEFAULT_HEIGHT),
        frames=getattr(_worker_context, "frames", DEFAULT_FRAMES),
        steps=getattr(_worker_context, "steps", EXPERIMENT_STEPS),
        video_shift=getattr(_worker_context, "video_shift", 12.0),
        audio_shift=getattr(_worker_context, "audio_shift", 3.0))
    if image_path:
        kwargs["image_path"] = image_path
    if last_image_path:
        kwargs["last_image_path"] = last_image_path
    return _original_generate_capture(pipeline, **kwargs)

test_app._generate_with_profile_capture = _generate_with_optional_i2v

_original_experimental_worker = _run_test_with_experimental_report

def _run_test_with_optional_i2v(*args, image_path=None, last_image_path=None, run_config=None, **kwargs):
    c = run_config or {}
    _worker_context.image_path = image_path
    _worker_context.last_image_path = last_image_path
    _worker_context.width = c.get("width", DEFAULT_WIDTH)
    _worker_context.height = c.get("height", DEFAULT_HEIGHT)
    _worker_context.frames = c.get("frames", DEFAULT_FRAMES)
    _worker_context.steps = c.get("steps", EXPERIMENT_STEPS)
    _worker_context.video_shift = c.get("video_shift", 12.0)
    _worker_context.audio_shift = c.get("audio_shift", 3.0)
    _worker_context.tokens_per_frame = _tokens_per_frame(_worker_context.width, _worker_context.height)
    test_app.STEPS = _worker_context.steps
    try:
        _original_experimental_worker(*args, **kwargs)
        with test_app._lock:
            report = test_app._state.get("result")
            if isinstance(report, dict):
                t = report.setdefault("test", {})
                t.update(mode="I2V" if image_path else "T2V",
                    width=_worker_context.width, height=_worker_context.height,
                    frames=_worker_context.frames, steps=_worker_context.steps,
                    video_shift=_worker_context.video_shift, audio_shift=_worker_context.audio_shift)
                if image_path:
                    t["first_frame_conditioning"] = True
                if last_image_path:
                    t["last_frame_conditioning"] = True
    finally:
        _worker_context.image_path = None
        _worker_context.last_image_path = None
        _worker_context.width, _worker_context.height = DEFAULT_WIDTH, DEFAULT_HEIGHT
        _worker_context.frames, _worker_context.steps = DEFAULT_FRAMES, EXPERIMENT_STEPS
        _worker_context.video_shift, _worker_context.audio_shift = 12.0, 3.0
        _worker_context.tokens_per_frame = TOKENS_PER_FRAME
        test_app.STEPS = EXPERIMENT_STEPS
        for temporary_image in (image_path, last_image_path):
            if temporary_image:
                try:
                    Path(temporary_image).unlink(missing_ok=True)
                except Exception:
                    pass

test_app._run_test = _run_test_with_optional_i2v

def _experimental_api_run():
    with test_app._lock:
        if test_app._state["worker_active"] or test_app._state["state"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A generation is already running."}), 409
    if not test_app.Q4_MODEL_PATH.is_file():
        return jsonify({"error": f"Q4_K model not found: {test_app.Q4_MODEL_PATH}"}), 400

    data = request.form
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Enter a prompt."}), 400
    try:
        width, height = int(data.get("width", DEFAULT_WIDTH)), int(data.get("height", DEFAULT_HEIGHT))
        frames, steps = int(data.get("frames", DEFAULT_FRAMES)), int(data.get("steps", EXPERIMENT_STEPS))
        frames = 5 + 17 * __import__("math").ceil((max(5, frames) - 5) / 17)
        if not (256 <= width <= 1024 and 256 <= height <= 1024 and width % 32 == 0 and height % 32 == 0):
            raise ValueError("Width and height must be 256–1024 and multiples of 32.")
        if not 5 <= frames <= 257:
            raise ValueError("H3 frame count must resolve to a valid 5 + 17*n count (maximum 243 within this test app).")
        if steps < 1:
            raise ValueError("Steps must be at least 1.")
        _tokens_per_frame(width, height)
        seed_raw = data.get("seed", "42")
        seed = int(seed_raw)
        if float(seed_raw) != seed:
            raise ValueError()
        budget = float(data.get("budget", "0.30"))
        cuda_row_tile = int(data.get("cudaRowTile", str(test_app.DEFAULT_CUDA_ROW_TILE)))
        turbo_strength = float(data.get("turboStrength", "1"))
        mystic_strength = float(data.get("mysticStrength", "0.9"))
        video_shift = float(data.get("videoShift", "12"))
        audio_shift = float(data.get("audioShift", "3"))
    except (TypeError, ValueError, OverflowError):
        return jsonify({"error": "Seed, budget, row tile and LoRA strengths must be valid numbers."}), 400
    if seed < -1 or budget not in test_app.BUDGETS or cuda_row_tile not in test_app.CUDA_ROW_TILE_OPTIONS:
        return jsonify({"error": "Invalid seed, attention budget or CUDA row tile."}), 400
    if not all(map(lambda x: __import__("math").isfinite(x) and x >= 0, (turbo_strength, mystic_strength, video_shift, audio_shift))):
        return jsonify({"error": "LoRA strengths must be finite and non-negative."}), 400

    turbo_path = str(data.get("turboPath", "")).strip()
    mystic_path = str(data.get("mysticPath", "")).strip()
    if turbo_path and not Path(turbo_path).expanduser().is_file():
        return jsonify({"error": f"FL2VA Turbo LoRA not found: {turbo_path}"}), 400
    if mystic_path and not Path(mystic_path).expanduser().is_file():
        return jsonify({"error": f"Mystic-V5 LoRA not found: {mystic_path}"}), 400

    upload_path = None
    last_upload_path = None
    upload_dir = Path(test_app.SETTINGS.output_dir) / "experimental_uploads"

    def _save_endpoint_upload(field_name, label):
        uploaded = request.files.get(field_name)
        if not uploaded or not uploaded.filename:
            return None
        suffix = Path(uploaded.filename).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError(f"{label} image must be PNG, JPG or WEBP.")
        payload = uploaded.read()
        if not payload or len(payload) > 20 * 1024 * 1024:
            raise ValueError(f"{label} image must be non-empty and no larger than 20 MB.")
        try:
            from io import BytesIO
            with Image.open(BytesIO(payload)) as probe:
                probe.verify()
        except Exception as exc:
            raise ValueError(f"Uploaded {label.lower()} image is not a valid image file.") from exc
        upload_dir.mkdir(parents=True, exist_ok=True)
        target = upload_dir / f"exp_{label.lower().replace('-', '_')}_{uuid.uuid4().hex}{suffix}"
        target.write_bytes(payload)
        return target

    try:
        upload_path = _save_endpoint_upload("image", "First-frame")
        last_upload_path = _save_endpoint_upload("last_image", "Last-frame")
    except ValueError as exc:
        for temporary_image in (upload_path, last_upload_path):
            if temporary_image:
                temporary_image.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400

    run_config = {"width": width, "height": height, "frames": frames, "steps": steps,
                  "video_shift": video_shift, "audio_shift": audio_shift}
    with test_app._lock:
        test_app._state.update(state="queued", worker_active=True, stage="Queued",
            completed=0, total=steps * 50, started=None,
            elapsed_seconds=0.0, result=None, error=None)
    try:
        threading.Thread(
            target=test_app._run_test,
            args=(prompt, seed, budget, cuda_row_tile, turbo_path, turbo_strength, mystic_path, mystic_strength),
            kwargs={"image_path": str(upload_path) if upload_path else None,
                    "last_image_path": str(last_upload_path) if last_upload_path else None,
                    "run_config": run_config},
            daemon=True, name="h3-proto-beta-test",
        ).start()
    except Exception:
        for temporary_image in (upload_path, last_upload_path):
            if temporary_image:
                temporary_image.unlink(missing_ok=True)
        with test_app._lock:
            test_app._state.update(worker_active=False, state="error", error="Could not start generation worker.")
        raise
    return jsonify({"state": "queued", "mode": "I2V" if upload_path else "T2V",
                    "last_frame": bool(last_upload_path)}), 202

test_app.app.view_functions["api_run"] = _experimental_api_run

if __name__ == "__main__":
    print(
        "[PROTO BETA] MiniMax H3 Studio: http://127.0.0.1:7876 | "
        f"window_radius={WINDOW_RADIUS} | default_steps={EXPERIMENT_STEPS} | canvas={DEFAULT_WIDTH}x{DEFAULT_HEIGHT}x{DEFAULT_FRAMES}",
        flush=True,
    )
    test_app.app.run(host="127.0.0.1", port=test_app.PORT, debug=False, threaded=True)
