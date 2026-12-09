"""MiniMax H3 FL2VA prototype studio using the validated Kitchen INT8 sparse backend.

Run with: python proto_app.py
"""
from __future__ import annotations

import io
import secrets
import ctypes
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file
from PIL import Image

from management.settings import SETTINGS
from engine.pipeline import H3Pipeline
from engine.h3_sparse_native.attention import smoke_test


app = Flask(__name__)
_lock = threading.RLock()
_active_pipeline = None
_upload_dir = Path(SETTINGS.output_dir) / "proto_uploads"
_upload_dir.mkdir(parents=True, exist_ok=True)

_state = {
    "state": "idle",
    "stage": "Ready when you are",
    "completed": 0,
    "total": 0,
    "started": None,
    "elapsed_seconds": 0.0,
    "result": None,
    "error": None,
    "video_path": None,
    "audio_path": None,
    "preflight": None,
}


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 Studio · Prototype</title>
<style>
:root{
  color-scheme:dark;--bg:#090b10;--panel:#11151e;--panel2:#151b26;--line:#252d3a;
  --text:#edf0f7;--muted:#858fa2;--pink:#f05cae;--pink2:#ff83c6;--green:#69d6a5;
  --green-bg:#10251e;--danger:#ff7587;--field:#0b0f16;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(ellipse at 82% -10%,#30203a 0,transparent 35%),radial-gradient(ellipse at 0 0,#17252a 0,transparent 28%),var(--bg);color:var(--text);font:14px/1.5 Inter,"Segoe UI",Arial,sans-serif;min-height:100vh}
.shell{max-width:1500px;margin:0 auto;padding:0 30px 32px}
header{height:86px;display:flex;align-items:center;border-bottom:1px solid var(--line);gap:14px}
.logo{width:42px;height:42px;border-radius:13px;background:linear-gradient(145deg,#352039,#15342c);border:1px solid #51405a;display:grid;place-items:center;font-weight:900;color:#ff8dc9;letter-spacing:-1px}
.brand{font-size:15px;font-weight:800;letter-spacing:.2px}.brand small{display:block;font-size:9px;letter-spacing:1.9px;color:var(--muted);font-weight:700;margin-top:1px}
.header-right{margin-left:auto;display:flex;align-items:center;gap:9px;flex-wrap:wrap;justify-content:flex-end}
.resource-chip{border:1px solid #303b4b;background:#0d131c;border-radius:9px;padding:6px 9px;min-width:104px}
.resource-chip span{display:block;color:#8995a8;font-size:8px;letter-spacing:1px;font-weight:850}
.resource-chip strong{display:block;color:#e5eaf2;font-size:11px;font-variant-numeric:tabular-nums;margin-top:1px}
.backend-chip{border:1px solid #315745;background:#10241d;color:var(--green);border-radius:30px;padding:7px 12px;font-size:10px;font-weight:800;letter-spacing:.6px}
.gpu-chip{color:#a7b0c1;font-size:11px}
main{display:grid;grid-template-columns:minmax(360px,.88fr) minmax(440px,1.12fr);gap:20px;padding-top:22px;align-items:start}
.column{display:flex;flex-direction:column;gap:18px;min-width:0}
.panel{background:linear-gradient(155deg,#151b26,#10141c);border:1px solid var(--line);border-radius:17px;padding:21px;box-shadow:0 16px 44px #0003;min-width:0}
.panel-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:17px}
.kicker{font-size:9px;letter-spacing:1.8px;color:#a5adbd;font-weight:850;margin-bottom:4px}
h1{font-size:22px;line-height:1.2;margin:0;letter-spacing:-.7px}h2{font-size:15px;margin:0;font-weight:780;letter-spacing:-.2px}
.subtle{color:var(--muted);font-size:11px}
.mode-pill{border:1px solid #3c3441;background:#211a27;color:#f28dc7;padding:5px 9px;border-radius:7px;font-size:9px;font-weight:850;letter-spacing:1px}
label{display:block;color:#b7bfce;font-size:10px;font-weight:750;letter-spacing:.35px;margin:11px 0 6px}
input,select,textarea{width:100%;background:var(--field);border:1px solid #2a3443;color:var(--text);border-radius:9px;padding:10px 11px;font:13px Inter,"Segoe UI",Arial,sans-serif;outline:none}
textarea{resize:vertical;min-height:105px;line-height:1.5}
input:focus,select:focus,textarea:focus{border-color:#d45a9e;box-shadow:0 0 0 2px #f05cae20}
input[type=file]{font-size:11px;padding:8px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px 12px}
.full{grid-column:1/-1}
.field-note{font-size:9px;color:#747f91;margin-top:5px}
.duration-guide{margin-top:12px;padding:11px 12px;background:#0c1119;border:1px solid #293342;border-radius:10px}
.duration-guide-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:7px}
.duration-guide-head b{font-size:9px;letter-spacing:.9px;color:#c4ccda}
.duration-guide-head span{font-size:9px;color:#8995a8}
.duration-table{width:100%;border-collapse:collapse;font-size:10px;font-variant-numeric:tabular-nums}
.duration-table th{text-align:left;color:#7f8b9e;font-size:8px;letter-spacing:.8px;font-weight:800;padding:4px 6px;border-bottom:1px solid #273140}
.duration-table td{padding:5px 6px;color:#d4dbe6;border-bottom:1px solid #1c2531}
.duration-table tr:last-child td{border-bottom:0}
.duration-table td:last-child{text-align:right;color:#f28bc3;font-weight:800}
.image-zone{margin-top:13px;border:1px dashed #48505f;background:#0d121a;border-radius:12px;padding:13px}
.image-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.image-head strong{font-size:10px;letter-spacing:.6px}
.remove{background:#26171f;color:#ff9cae;border:1px solid #593341;border-radius:7px;padding:6px 9px;font-size:10px;font-weight:750;cursor:pointer}
.remove:disabled{opacity:.35;cursor:not-allowed}
#imagePreview{display:none;max-width:100%;max-height:210px;object-fit:contain;border-radius:8px;margin:10px auto 0}
.actions{display:grid;grid-template-columns:1fr auto;gap:10px;margin-top:17px}
button{font-family:inherit;cursor:pointer}
.generate{border:0;border-radius:10px;padding:12px 16px;background:linear-gradient(105deg,#ee5eaa,#ff8cc7);color:#210d1b;font-size:12px;font-weight:900;letter-spacing:.3px;box-shadow:0 6px 20px #ed5ca933}
.generate:hover:not(:disabled){filter:brightness(1.08);transform:translateY(-1px)}
.generate:disabled{opacity:.4;cursor:not-allowed}
.cancel{border:1px solid #663341;border-radius:10px;padding:11px 15px;background:#281821;color:#ff9baa;font-size:11px;font-weight:800}
.cancel:disabled{opacity:.35;cursor:not-allowed}
.fixed-note{margin-top:13px;padding:10px 12px;background:#10231d;border:1px solid #284d3d;border-radius:9px;color:#a4e5c6;font-size:10px}
.fixed-note b{color:#76dfae}
.live-state{display:flex;align-items:center;gap:8px;font-size:10px;font-weight:850;letter-spacing:1px;color:#aab3c2}
.dot{width:7px;height:7px;border-radius:50%;background:#667184}.dot.running{background:var(--pink);box-shadow:0 0 12px #f05cae}
.progress-shell{margin-top:17px}
.progress-meta{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.progress-meta span:first-child{font-size:10px;color:#b4bdcc;font-weight:700}
.progress-track{height:27px;border-radius:999px;background:#080b11;border:1px solid #34303d;overflow:hidden;position:relative;box-shadow:inset 0 2px 5px #0008}
.progress-fill{height:100%;width:0%;border-radius:999px;background:linear-gradient(90deg,#d94399,#f05cae 62%,#ff9acb);box-shadow:0 0 18px #f05cae66;transition:width .28s ease}
.progress-percent{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:900;letter-spacing:.4px;color:#fff;text-shadow:0 1px 3px #4b1235;pointer-events:none;font-variant-numeric:tabular-nums}
.progress-sub{display:flex;justify-content:space-between;gap:12px;margin-top:8px;color:#8f99aa;font-size:9px}
.progress-sub strong{color:#d7dce6;font-size:10px;font-variant-numeric:tabular-nums}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin-top:17px}
.metric{background:#0c1119;border:1px solid #252f3d;border-radius:10px;padding:11px;min-width:0}
.metric span{display:block;font-size:8px;letter-spacing:1px;color:#818c9f;font-weight:850}
.metric strong{display:block;font-size:16px;margin-top:4px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.stage{margin-top:15px;padding:11px 12px;border-radius:9px;background:#0c121a;border:1px solid #242f3d}
.stage small{display:block;color:#818c9f;font-size:8px;letter-spacing:1.1px;font-weight:850;margin-bottom:3px}
.stage strong{font-size:11px;font-weight:700}
.preview{background:#080b10;border:1px solid #273140;border-radius:12px;overflow:hidden;min-height:240px;display:flex;align-items:center;justify-content:center}
.preview video{width:100%;max-height:520px;display:block;background:#000}
.empty-preview{text-align:center;padding:45px 20px;color:#818b9c}
.empty-icon{width:46px;height:46px;border:1px solid #394555;border-radius:14px;display:grid;place-items:center;margin:0 auto 12px;color:#f08bc3;font-size:21px}
.empty-preview b{display:block;font-size:11px;color:#c3cad5;margin-bottom:4px}
.empty-preview span{font-size:10px}
audio{width:100%;margin-top:12px}
.result-head{display:flex;align-items:center;justify-content:space-between;margin:0 0 12px}
.download{color:#8be0b8;text-decoration:none;font-size:10px;font-weight:800}
.download:hover{text-decoration:underline}
.report{margin-top:14px;background:#0a0e15;border:1px solid #252e3a;border-radius:10px;padding:12px;color:#9da9ba;font:10px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:230px;overflow:auto}
[hidden]{display:none!important}
footer{text-align:center;color:#5e6879;font-size:9px;padding:23px 0 0;letter-spacing:.4px}
@media(max-width:980px){.shell{padding:0 16px 24px}main{grid-template-columns:1fr}.header-right{gap:7px}.gpu-chip{display:none}}
@media(max-width:560px){.panel{padding:16px}.grid{gap:4px 9px}.metrics{grid-template-columns:repeat(3,minmax(0,1fr))}.metric strong{font-size:13px}.actions{grid-template-columns:1fr}.cancel{padding:10px}}
/* Reference preview cards: shared visual treatment */
.reference-preview{margin-top:10px;background:linear-gradient(145deg,#111a26,#080d14);border:1px solid #303d50;border-radius:12px;overflow:hidden;box-shadow:0 8px 22px #0003}
.reference-preview-media{height:220px;display:flex;align-items:center;justify-content:center;padding:10px;background:radial-gradient(ellipse at center,#172130,#080d14 72%);border-bottom:1px solid #263244}
.reference-preview-media img{display:block;max-width:100%;max-height:200px;width:100%;height:100%;object-fit:contain;object-position:center;border-radius:5px}
#imagePreview{display:block;max-width:100%;max-height:200px;width:100%;height:100%;object-fit:contain;object-position:center;border-radius:5px;margin:0 auto}
.reference-preview-meta{padding:9px 11px;display:flex;align-items:center;justify-content:space-between;gap:12px;min-width:0}
.reference-preview-name{font-size:10px;font-weight:700;color:#dce4ef;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.reference-preview-dimensions{font-size:9px;color:#8492a7;white-space:nowrap;font-variant-numeric:tabular-nums}
.reference-preview-empty{height:100px;display:grid;place-items:center;color:#818b9c;font-size:10px}

</style>
</head>
<body>
<div class="shell">
<header>
  <div class="logo">H3</div>
  <div class="brand">H3 STUDIO <small>LOW-VRAM VIDEO GENERATION</small></div>
  <div class="header-right">
    <div class="resource-chip"><span>SYSTEM RAM</span><strong id="ramUsage">— / — GB</strong></div>
    <div class="resource-chip"><span>GPU VRAM</span><strong id="vramUsage">— / — GB</strong></div>
    <span class="gpu-chip" id="gpuName">Checking GPU…</span>
    <span class="backend-chip">KITCHEN INT8 · 64Q × 32KV</span>
  </div>
</header>
<main>
  <section class="column">
    <div class="panel">
      <div class="panel-head">
        <div><div class="kicker">CREATE</div><h1>Generation setup</h1></div>
        <span class="mode-pill" id="modePill">TEXT TO VIDEO</span>
      </div>
      <form id="generationForm">
        <label for="prompt">PROMPT</label>
        <textarea id="prompt" name="prompt" required placeholder="Describe the scene, motion, camera and sound…">A cinematic close-up of a musician playing piano in a warmly lit room, natural performance and synchronized sound.</textarea>
        <div class="grid">
          <div><label for="width">WIDTH</label><input id="width" name="width" type="number" min="32" step="32" value="480"></div>
          <div><label for="height">HEIGHT</label><input id="height" name="height" type="number" min="32" step="32" value="480"></div>
          <div><label for="frames">FRAMES</label><input id="frames" name="frames" type="number" min="5" step="17" value="39"><div class="field-note">5 + 17 × n</div></div>
          <div><label for="fps">FRAME RATE</label><input id="fps" name="fps" type="number" min="1" step="1" value="24"></div>
          <div><label for="steps">STEPS</label><input id="steps" name="steps" type="number" min="1" step="1" value="4"></div>
          <div><label for="seed">SEED</label><input id="seed" name="seed" type="number" min="-1" step="1" value="42"><div class="field-note">Use -1 for random; minimum is -1.</div></div>
          <div><label for="sampler">SAMPLER</label><select id="sampler" name="sampler"><option value="euler" selected>Euler</option><option value="res_multistep">RES multistep</option></select></div>
          <div><label for="budget">SPARSE BUDGET</label><input id="budget" value="30% · validated" disabled></div>
        </div>
        <div class="duration-guide">
          <div class="duration-guide-head"><b>FRAME / CLIP LENGTH GUIDE</b><span id="durationFps">At 24 FPS</span></div>
          <table class="duration-table"><thead><tr><th>FRAMES</th><th style="text-align:right">DURATION</th></tr></thead><tbody id="durationRows"></tbody></table>
          <div class="field-note">Duration = frames ÷ frame rate. Updates when FPS changes.</div>
        </div>
        <div class="image-zone">
          <div class="image-head"><strong>FIRST FRAME · OPTIONAL I2V</strong><button class="remove" id="removeImage" type="button" disabled>Remove image</button></div>
          <input id="image" name="image" type="file" accept="image/png,image/jpeg,image/webp">
          <div class="reference-preview" id="referencePreview" hidden>
            <div class="reference-preview-media"><img id="imagePreview" alt="First-frame preview"></div>
            <div class="reference-preview-meta"><span class="reference-preview-name" id="imagePreviewName"></span><span class="reference-preview-dimensions" id="imagePreviewDimensions"></span></div>
          </div>
          <div class="field-note" id="imageNote">No image selected. Leave empty for text-to-video.</div>
        </div>
        <div class="grid" style="margin-top:10px">
          <div class="full"><label for="loraPath">TURBO LoRA PATH · OPTIONAL</label><input id="loraPath" name="lora_path" type="text" placeholder="Path to Turbo LoRA .safetensors"></div>
          <div><label for="loraStrength">TURBO STRENGTH</label><input id="loraStrength" name="lora_strength" type="number" step="0.05" value="1"></div>
          <div class="full"><label for="mysticPath">MYSTIC LoRA PATH · OPTIONAL</label><input id="mysticPath" name="mystic_lora_path" type="text" placeholder="Path to Mystic LoRA .safetensors"></div>
          <div><label for="mysticStrength">MYSTIC STRENGTH</label><input id="mysticStrength" name="mystic_lora_strength" type="number" step="0.05" value="0.9"></div>
        </div>
        <div class="fixed-note"><b>Fixed attention backend:</b> Kitchen INT8 sparse 64Q × 32KV. Full-context alternatives are intentionally not included in this prototype. The tested 30% video-attention budget is used for every run.</div>
        <div class="actions">
          <button class="generate" id="generateButton" type="submit">GENERATE VIDEO + AUDIO</button>
          <button class="cancel" id="cancelButton" type="button" disabled>CANCEL</button>
        </div>
      </form>
    </div>
  </section>
  <section class="column">
    <div class="panel">
      <div class="panel-head">
        <div><div class="kicker">LIVE ACTIVITY</div><h2>Generation progress</h2></div>
        <div class="live-state"><span class="dot" id="liveDot"></span><span id="jobState">IDLE</span></div>
      </div>
      <div class="progress-shell">
        <div class="progress-meta"><span id="progressLabel">Waiting for a generation</span><span class="subtle">FL2VA · JOINT AV</span></div>
        <div class="progress-track"><div class="progress-fill" id="progressFill"></div><div class="progress-percent" id="progressPercent">0%</div></div>
        <div class="progress-sub"><span>Elapsed <strong id="elapsed">00:00:00</strong></span><span>ETA <strong id="eta">—</strong></span></div>
      </div>
      <div class="metrics">
        <div class="metric"><span>BLOCKS</span><strong id="blockCount">—</strong></div>
        <div class="metric"><span>WALL TIME</span><strong id="wallTime">—</strong></div>
        <div class="metric"><span>SAMPLER</span><strong id="samplerTime">—</strong></div>
      </div>
      <div class="stage"><small>CURRENT STAGE</small><strong id="stageText">Ready when you are</strong></div>
      <pre class="report" id="report" hidden></pre>
    </div>
    <div class="panel">
      <div class="result-head"><div><div class="kicker">OUTPUT</div><h2>Generated video</h2></div><a class="download" id="videoDownload" href="#" hidden>DOWNLOAD MP4 ↗</a></div>
      <div class="preview">
        <div class="empty-preview" id="emptyPreview"><div class="empty-icon">▶</div><b>Your result will appear here</b><span>Video and synchronized audio are generated together.</span></div>
        <video id="resultVideo" controls playsinline hidden></video>
      </div>
      <audio id="resultAudio" controls hidden></audio>
      <div class="result-head" style="margin-top:16px"><h2 style="font-size:12px">Generated audio</h2><a class="download" id="audioDownload" href="#" hidden>DOWNLOAD WAV ↗</a></div>
    </div>
  </section>
</main>
<footer>H3 STUDIO PROTOTYPE · LOCAL INFERENCE · KITCHEN INT8 SPARSE ATTENTION</footer>
</div>
<script>
const $=id=>document.getElementById(id);
const form=$('generationForm');
let pollTimer=null,previewUrl=null,lastResultKey=null;
const STORAGE_KEY='h3_proto_generation_settings_v1';
const persistedFields=['prompt','width','height','frames','fps','steps','seed','sampler','loraPath','loraStrength','mysticPath','mysticStrength'];
function saveSettings(){
 try{
  const values={};
  for(const id of persistedFields)values[id]=$(id).value;
  localStorage.setItem(STORAGE_KEY,JSON.stringify(values));
 }catch(error){console.warn('Could not save generation settings:',error);}
}
function restoreSettings(){
 try{
  const raw=localStorage.getItem(STORAGE_KEY);
  if(!raw)return;
  const values=JSON.parse(raw);
  if(!values||typeof values!=='object'||Array.isArray(values))return;
  for(const id of persistedFields){
   if(typeof values[id]==='string')$(id).value=values[id];
  }
 }catch(error){console.warn('Could not restore generation settings:',error);}
}
restoreSettings();
for(const id of persistedFields){
 $(id).addEventListener('input',saveSettings);
 $(id).addEventListener('change',saveSettings);
}
const clock=s=>{s=Math.max(0,Math.floor(Number(s)||0));return [Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(v=>String(v).padStart(2,'0')).join(':')};
function setProgress(value){const p=Math.max(0,Math.min(100,Number(value)||0));$('progressFill').style.width=p+'%';$('progressPercent').textContent=Math.round(p)+'%';}
function setBusy(busy){$('generateButton').disabled=busy;$('cancelButton').disabled=!busy;$('generateButton').textContent=busy?'GENERATING…':'GENERATE VIDEO + AUDIO';}
function updateDurationGuide(){const fps=Math.max(0.01,Number($('fps').value)||24);$('durationFps').textContent='At '+fps+' FPS';const counts=[22,39,56,73,90];$('durationRows').innerHTML=counts.map(n=>'<tr><td>'+n+'</td><td>'+(n/fps).toFixed(2)+' sec</td></tr>').join('');}
$('fps').addEventListener('input',updateDurationGuide);updateDurationGuide();
function updateMode(){const i=$('image').files.length>0;$('modePill').textContent=i?'IMAGE TO VIDEO':'TEXT TO VIDEO';$('imageNote').textContent=i?$('image').files[0].name+' · First-frame conditioning enabled':'No image selected. Leave empty for text-to-video.';}
function clearImagePreview(){if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=null;$('imagePreview').removeAttribute('src');$('referencePreview').hidden=true;$('imagePreviewName').textContent='';$('imagePreviewDimensions').textContent='';}
$('image').addEventListener('change',()=>{const f=$('image').files[0];clearImagePreview();if(f){previewUrl=URL.createObjectURL(f);$('imagePreview').src=previewUrl;$('referencePreview').hidden=false;$('imagePreviewName').textContent=f.name;$('imagePreviewDimensions').textContent='Loading…';$('imagePreview').onload=()=>{$('imagePreviewDimensions').textContent=$('imagePreview').naturalWidth+' × '+$('imagePreview').naturalHeight+' · '+(f.size/1048576).toFixed(2)+' MB'};$('removeImage').disabled=false;}else{$('removeImage').disabled=true;}updateMode();});
$('removeImage').addEventListener('click',()=>{$('image').value='';clearImagePreview();$('removeImage').disabled=true;updateMode();});
async function refresh(){
 try{
  const response=await fetch('/api/state',{cache:'no-store'}),s=await response.json();
  const active=['queued','running','cancelling'].includes(s.state);
  $('jobState').textContent=(s.state||'idle').toUpperCase();$('liveDot').className='dot'+(active?' running':'');
  $('stageText').textContent=s.stage||'Ready';$('elapsed').textContent=clock(s.elapsed_seconds);
  $('blockCount').textContent=s.total?(s.completed+' / '+s.total):'—';
  $('progressLabel').textContent=s.total?'Transformer blocks · '+s.completed+' / '+s.total:(active?'Preparing model and prompt conditioning':'Waiting for a generation');
  const pct=s.total?100*s.completed/s.total:(s.state==='completed'?100:0);setProgress(pct);
  if(s.total&&s.completed>0&&active){$('eta').textContent=clock((s.elapsed_seconds/s.completed)*(s.total-s.completed));}
  else $('eta').textContent=s.state==='completed'?'Complete':active?'Calculating…':'—';
  setBusy(active);
  if(s.error){$('stageText').textContent=s.error;$('report').hidden=false;$('report').textContent=s.error;}
  if(s.result){
   $('wallTime').textContent=clock(s.result.wall_seconds);$('samplerTime').textContent=clock(s.result.sampler_seconds);
   $('report').hidden=false;$('report').textContent=JSON.stringify(s.result.report,null,2);
   const key=s.result.video_url+'|'+s.result.audio_url;
   if(lastResultKey!==key){
    lastResultKey=key;
    $('resultVideo').src=s.result.video_url+'?v='+Date.now();$('resultVideo').hidden=false;$('emptyPreview').hidden=true;
    $('resultAudio').src=s.result.audio_url+'?v='+Date.now();$('resultAudio').hidden=false;
    $('videoDownload').href=s.result.video_url;$('videoDownload').hidden=false;
    $('audioDownload').href=s.result.audio_url;$('audioDownload').hidden=false;
   }
  }
  if(!active&&pollTimer){clearInterval(pollTimer);pollTimer=null;}
 }catch(e){$('stageText').textContent='Status connection interrupted: '+e.message;}
}
form.addEventListener('submit',async event=>{
 event.preventDefault();
 const prompt=$('prompt').value.trim();if(!prompt){$('prompt').focus();return;}
 $('resultVideo').pause();$('resultVideo').removeAttribute('src');$('resultVideo').load();$('resultVideo').hidden=true;
 $('resultAudio').pause();$('resultAudio').removeAttribute('src');$('resultAudio').load();$('resultAudio').hidden=true;
 $('emptyPreview').hidden=false;$('videoDownload').hidden=true;$('audioDownload').hidden=true;
 $('report').hidden=true;$('wallTime').textContent='—';$('samplerTime').textContent='—';lastResultKey=null;
 const data=new FormData(form);
 try{
  const response=await fetch('/api/run',{method:'POST',body:data}),payload=await response.json();
  if(!response.ok)throw new Error(payload.error||'Could not start generation');
  setBusy(true);setProgress(0);$('eta').textContent='Calculating…';
  if(pollTimer)clearInterval(pollTimer);pollTimer=setInterval(refresh,800);await refresh();
 }catch(error){$('stageText').textContent=error.message;$('report').hidden=false;$('report').textContent=error.message;}
});
$('cancelButton').addEventListener('click',async()=>{
 $('cancelButton').disabled=true;
 try{const r=await fetch('/api/cancel',{method:'POST'}),d=await r.json();if(!r.ok)throw new Error(d.error||'Cancel rejected');$('stageText').textContent='Cancellation requested…';}
 catch(e){$('stageText').textContent=e.message;}
});
async function refreshResources(){try{const r=await fetch('/api/runtime',{cache:'no-store'}),d=await r.json();$('gpuName').textContent=d.gpu||'CUDA GPU unavailable';$('ramUsage').textContent=d.ram_used_gb==null?'Unavailable':d.ram_used_gb.toFixed(1)+' / '+d.ram_total_gb.toFixed(1)+' GB';$('vramUsage').textContent=d.vram_used_gb==null?'Unavailable':d.vram_used_gb.toFixed(1)+' / '+d.vram_total_gb.toFixed(1)+' GB';}catch(e){$('gpuName').textContent='GPU status unavailable';}}
refreshResources();setInterval(refreshResources,2000);
refresh();setInterval(()=>{if(!pollTimer)refresh();},3000);
</script>
</body>
</html>"""


def _pipeline_factory() -> H3Pipeline:
    return H3Pipeline(
        model_path=SETTINGS.model_path,
        qwen_path=SETTINGS.qwen_model_path,
        clip_projection_path=SETTINGS.clip_projection_path,
        video_vae_path=SETTINGS.video_vae_path,
        audio_vae_path=SETTINGS.audio_vae_path,
        output_dir=SETTINGS.output_dir,
        qwen_gpu_layers=SETTINGS.qwen_gpu_layers,
    )


def _run_generation(args: dict) -> None:
    global _active_pipeline
    started = time.perf_counter()
    pipeline = None
    image_path = args.get("image_path")

    def on_progress(done: int, total: int) -> None:
        with _lock:
            _state.update(
                completed=int(done), total=int(total),
                elapsed_seconds=time.perf_counter() - started,
            )

    def on_stage(value: str) -> None:
        with _lock:
            _state.update(
                stage=str(value),
                elapsed_seconds=time.perf_counter() - started,
            )

    try:
        pipeline = _pipeline_factory()
        with _lock:
            _active_pipeline = pipeline
            _state.update(
                state="running", stage="Loading Kitchen INT8 sparse backend",
                completed=0, total=0, started=started, elapsed_seconds=0.0,
                result=None, error=None, preflight=None,
            )
        pipeline.reset_cancel()
        preflight = smoke_test()
        with _lock:
            _state["preflight"] = preflight
            _state["stage"] = "Kitchen INT8 sparse preflight passed"
        if isinstance(preflight, dict) and preflight.get("passed") is False:
            raise RuntimeError("Kitchen INT8 sparse native preflight failed.")

        result = pipeline.generate(
            prompt=args["prompt"],
            width=args["width"],
            height=args["height"],
            frames=args["frames"],
            fps=args["fps"],
            steps=args["steps"],
            seed=args["seed"],
            sampler=args["sampler"],
            image_path=image_path,
            sparse_video_budget=0.30,
            use_triton_attention=False,
            trim_working_set=True,
            trim_interval_blocks=10,
            keep_hidden_on_cuda=False,
            lora_path=args["lora_path"] or None,
            lora_strength=args["lora_strength"],
            mystic_lora_path=args["mystic_lora_path"] or None,
            mystic_lora_strength=args["mystic_lora_strength"],
            progress_callback=on_progress,
            stage_callback=on_stage,
        )
        wall_seconds = time.perf_counter() - started
        report = {
            "attention_backend": "Kitchen INT8 sparse 64Q x 32KV",
            "backend_preflight": preflight,
            "video_attention_budget": 0.30,
            "schedule": "68.33% early ramp to 30% target across up to 8 evaluations",
            "dimensions": f'{result.get("width")}x{result.get("height")}',
            "frames": result.get("frames"),
            "steps": result.get("steps"),
            "sampler_seconds": result.get("elapsed_seconds"),
            "wall_seconds": round(wall_seconds, 2),
            "video_latent_shape": result.get("video_latent_shape"),
            "audio_latent_shape": result.get("audio_latent_shape"),
            "stream_memory": result.get("stream_memory"),
            "memory": result.get("memory"),
            "seed": args["seed"],
            "requested_seed": args.get("requested_seed", args["seed"]),
            "lora": result.get("lora"),
        }
        with _lock:
            _state.update(
                state="completed", stage="Generation complete",
                completed=max(_state["completed"], _state["total"]),
                elapsed_seconds=wall_seconds,
                result=report,
                video_path=result["video_path"],
                audio_path=result["audio_path"],
            )
    except Exception as exc:
        with _lock:
            cancelled = type(exc).__name__ == "GenerationCancelled"
            _state.update(
                state="cancelled" if cancelled else "error",
                stage="Generation cancelled" if cancelled else "Generation failed",
                error=None if cancelled else f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.perf_counter() - started,
            )
    finally:
        if image_path:
            try:
                Path(image_path).unlink(missing_ok=True)
            except OSError:
                pass
        if pipeline is not None:
            try:
                pipeline.close()
            except Exception:
                pass
        with _lock:
            _active_pipeline = None


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/runtime")
def runtime():
    import torch
    available = torch.cuda.is_available()
    ram_used_gb = ram_total_gb = None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            ram_total_gb = mem.ullTotalPhys / (1024 ** 3)
            ram_used_gb = (mem.ullTotalPhys - mem.ullAvailPhys) / (1024 ** 3)
    except Exception:
        pass
    vram_used_gb = vram_total_gb = None
    if available:
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            vram_total_gb = total_bytes / (1024 ** 3)
            vram_used_gb = (total_bytes - free_bytes) / (1024 ** 3)
        except Exception:
            pass
    return jsonify({
        "cuda": available,
        "ram_used_gb": ram_used_gb, "ram_total_gb": ram_total_gb,
        "vram_used_gb": vram_used_gb, "vram_total_gb": vram_total_gb,
        "gpu": torch.cuda.get_device_name(0) if available else None,
        "capability": list(torch.cuda.get_device_capability(0)) if available else None,
        "attention_backend": "Kitchen INT8 sparse 64Q x 32KV",
        "video_attention_budget": 0.30,
    })


@app.post("/api/run")
def run():
    with _lock:
        if _state["state"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A generation is already running."}), 409

    image_path = None
    try:
        data = request.form
        prompt = str(data.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Enter a prompt.")
        width = int(data.get("width", 480))
        height = int(data.get("height", 480))
        frames = int(data.get("frames", 39))
        fps = float(data.get("fps", 24))
        steps = int(data.get("steps", 4))
        requested_seed = int(data.get("seed", 42))
        if requested_seed < -1:
            raise ValueError("Seed must be -1 (random) or a non-negative integer.")
        seed = secrets.randbelow(2**31 - 1) if requested_seed == -1 else requested_seed
        sampler = str(data.get("sampler", "euler"))
        lora_path = str(data.get("lora_path", "")).strip()
        lora_strength = float(data.get("lora_strength", 1.0))
        mystic_lora_path = str(data.get("mystic_lora_path", "")).strip()
        mystic_lora_strength = float(data.get("mystic_lora_strength", 0.9))

        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError("Width and height must be positive multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Frames must be 5 + 17*n (5, 22, 39, 56, ...).")
        if steps < 1:
            raise ValueError("Steps must be at least 1.")
        if fps <= 0:
            raise ValueError("FPS must be positive.")
        if sampler not in {"euler", "res_multistep"}:
            raise ValueError("Unsupported sampler.")

        upload = request.files.get("image")
        if upload and upload.filename:
            payload = upload.stream.read(20 * 1024 * 1024 + 1)
            if len(payload) > 20 * 1024 * 1024:
                raise ValueError("Reference image must be 20 MB or smaller.")
            with Image.open(io.BytesIO(payload)) as check:
                image_format = check.format
                if image_format not in {"PNG", "JPEG", "WEBP", "BMP"}:
                    raise ValueError("Use a PNG, JPEG, WEBP, or BMP reference image.")
                check.verify()
            suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}[image_format]
            image_path = str(_upload_dir / (uuid.uuid4().hex + suffix))
            Path(image_path).write_bytes(payload)

        args = {
            "prompt": prompt, "width": width, "height": height,
            "frames": frames, "fps": fps, "steps": steps, "seed": seed,
            "sampler": sampler, "image_path": image_path,
            "requested_seed": requested_seed,
            "lora_path": lora_path, "lora_strength": lora_strength,
            "mystic_lora_path": mystic_lora_path,
            "mystic_lora_strength": mystic_lora_strength,
        }
        with _lock:
            _state.update(
                state="queued", stage="Queued",
                completed=0, total=0, started=None, elapsed_seconds=0.0,
                result=None, error=None, video_path=None, audio_path=None,
                preflight=None,
            )
        threading.Thread(
            target=_run_generation, args=(args,),
            daemon=True, name="h3-prototype-generation",
        ).start()
        return jsonify({"state": "queued"}), 202
    except (TypeError, ValueError, OSError) as exc:
        if image_path:
            Path(image_path).unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400


@app.get("/api/state")
def api_state():
    with _lock:
        state = dict(_state)
        state.pop("started", None)
        state.pop("video_path", None)
        state.pop("audio_path", None)
        if state["state"] in {"running", "cancelling"} and _state["started"] is not None:
            state["elapsed_seconds"] = time.perf_counter() - _state["started"]
        if state.get("result"):
            state["result"] = {
                "report": state["result"],
                "wall_seconds": state["result"]["wall_seconds"],
                "sampler_seconds": state["result"]["sampler_seconds"],
                "video_url": "/api/video",
                "audio_url": "/api/audio",
            }
        return jsonify(state)


@app.post("/api/cancel")
def cancel():
    with _lock:
        pipeline = _active_pipeline
        if pipeline is None:
            return jsonify({"accepted": False, "error": "No active generation."}), 409
        _state["state"] = "cancelling"
    pipeline.cancel()
    return jsonify({"accepted": True})


@app.get("/api/video")
def video_file():
    with _lock:
        path = _state.get("video_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated video is available."}), 404
    return send_file(path, mimetype="video/mp4")


@app.get("/api/audio")
def audio_file():
    with _lock:
        path = _state.get("audio_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated audio is available."}), 404
    return send_file(path, mimetype="audio/wav")


if __name__ == "__main__":
    app.run(host=SETTINGS.host, port=7866, debug=False, threaded=True)
