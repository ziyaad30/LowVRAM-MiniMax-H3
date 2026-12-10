"""Standalone dark REF2VA image-reference generation studio.

Run: python ref2va_app.py
Open: http://127.0.0.1:7869
"""
from __future__ import annotations

import io
import ctypes
import logging
import math
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_file
from PIL import Image, UnidentifiedImageError

from engine.ref2va_pipeline import Ref2VAPipeline

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024
_lock = threading.RLock()
_state = {
    "status": "idle", "stage": "Ready", "completed": 0, "total": 0,
    "elapsed_seconds": 0.0, "result": None, "error": None,
    "video_path": None, "audio_path": None, "started": None,
}
_pipeline: Ref2VAPipeline | None = None

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · REF2VA Studio</title>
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

#previews{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:11px;margin-top:14px}
.thumb{position:relative;background:linear-gradient(145deg,#111a26,#080d14);border:1px solid #303d50;border-radius:12px;overflow:hidden;min-width:0;box-shadow:0 8px 22px #0003;transition:border-color .15s,transform .15s}
.thumb:hover{border-color:#8d5279;transform:translateY(-2px)}
.thumb-media{height:190px;display:flex;align-items:center;justify-content:center;padding:8px;background:radial-gradient(ellipse at center,#172130,#080d14 72%);border-bottom:1px solid #263244}
.thumb img{display:block;width:100%;height:100%;object-fit:contain;object-position:center;border-radius:5px}
.thumb-index{position:absolute;left:9px;top:9px;min-width:23px;height:23px;padding:0 6px;display:grid;place-items:center;border:1px solid #ffffff26;border-radius:7px;background:#080d14dd;color:#f4d5e8;font-size:10px;font-weight:850}
.thumb-remove{position:absolute;right:8px;top:8px;width:25px;height:25px;padding:0;display:grid;place-items:center;background:#101722dd;color:#fff;border:1px solid #69778b;border-radius:7px;font-size:16px;line-height:1;box-shadow:none;opacity:.82}
.thumb-meta{padding:8px 10px 9px;min-width:0}.thumb-name{display:block;color:#dce4ef;font-size:10px;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.thumb-dimensions{display:block;color:#8492a7;font-size:9px;margin-top:3px;font-variant-numeric:tabular-nums}
@media(max-width:560px){ #previews{grid-template-columns:repeat(2,minmax(0,1fr))}.thumb-media{height:150px}}
</style></head><body> 
<div class="shell">
<header>
  <div class="logo">H3</div>
  <div class="brand">H3 STUDIO <small>LOW-VRAM VIDEO GENERATION</small></div>
  <div class="header-right"><div class="resource-chip"><span>SYSTEM RAM</span><strong id="ramUsage">— / — GB</strong></div><div class="resource-chip"><span>GPU VRAM</span><strong id="vramUsage">— / — GB</strong></div><span class="gpu-chip" id="gpuName">Checking GPU…</span><span class="backend-chip">KITCHEN INT8 · 64Q × 32KV</span><span class="mode-pill">REF2VA · IMAGE REFERENCE</span></div>
</header>
<main>
  <section class="column">
    <div class="panel">
      <div class="panel-head"><div><div class="kicker">CREATE</div><h1>Generation setup</h1></div><span class="mode-pill" id="job-pill">READY</span></div>
      <div class="image-zone">
        <div class="image-head"><strong>REFERENCE IMAGES · 1–9</strong><span class="subtle" id="image-count">0 / 9 images</span></div>
        <label for="images">REFERENCE IMAGES</label><input id="images" type="file" accept="image/*" multiple>
        <div id="previews"></div>
        <div class="field-note">Images retain their aspect ratios. The same prepared RGB pixels feed Qwen vision and the H3 video VAE.</div>
      </div>
      <div class="fixed-note"><b>REF2VA image-reference generation.</b> This is separate from FL2VA first-frame I2V.</div>
      <label for="prompt">PROMPT</label><textarea id="prompt" placeholder="Describe the video you want to generate…"></textarea>
      <div class="grid">
        <div><label for="width">WIDTH</label><input id="width" type="number" value="256" min="32" step="32"></div>
        <div><label for="height">HEIGHT</label><input id="height" type="number" value="480" min="32" step="32"></div>
        <div><label for="frames">FRAMES</label><input id="frames" type="number" value="5" min="5" step="17"></div>
        <div><label for="fps">FRAME RATE</label><input id="fps" type="number" value="24" min="1" step="1"></div>
        <div><label for="steps">STEPS</label><input id="steps" type="number" value="4" min="1" step="1"></div>
        <div><label for="seed">SEED</label><input id="seed" type="number" value="42" min="0" step="1"></div>
      </div>
      <div class="lora-section">
        <div class="panel-head"><div><div class="kicker">MODEL ADAPTERS</div><h2>LoRA configuration</h2></div></div>
        <div class="lora-card">
          <label for="turbo_lora_path">TURBO LORA FILE</label><input id="turbo_lora_path" type="text" value="C:\Users\User\PycharmProjects\pythonProject\models\loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors">
          <div class="lora-strength"><label for="turbo_lora_strength">TURBO STRENGTH</label><input id="turbo_lora_strength" type="number" value="1.0" min="0" max="4" step="0.05"></div>
        </div>
        <div class="lora-card" style="margin-top:10px">
          <label for="mystic_lora_path">MYSTIC LORA FILE</label><input id="mystic_lora_path" type="text" value="C:\Users\User\PycharmProjects\pythonProject\models\loras\Mystic-V5-ref2va.safetensors">
          <div class="lora-strength"><label for="mystic_lora_strength">MYSTIC STRENGTH</label><input id="mystic_lora_strength" type="number" value="1.0" min="0" max="4" step="0.05"></div>
        </div>
      </div>
      <div class="actions"><button class="generate" id="run">GENERATE VIDEO + AUDIO</button><button class="cancel" id="cancel" disabled>CANCEL</button></div>
    </div>
  </section>
  <section class="column">
    <div class="panel">
      <div class="panel-head"><div><div class="kicker">LIVE ACTIVITY</div><h2>Generation progress</h2></div><div class="live-state"><span class="dot" id="liveDot"></span><span id="jobState">IDLE</span></div></div>
      <div class="progress-shell"><div class="progress-meta"><span id="stage">Ready when you are</span><span class="subtle" id="elapsed">00:00:00</span></div><div class="progress-track"><div class="progress-fill" id="progress"></div><div class="progress-percent" id="percent">0%</div></div><div class="progress-sub"><span>Transformer blocks <strong id="blocks">0 / 0</strong></span><span>ETA <strong id="eta">Calculating…</strong></span></div></div>
      <div class="stage"><small>ATTENTION BACKEND</small><strong>Kitchen INT8 sparse · 64Q × 32KV · 30% video budget</strong></div>
      <pre class="report" id="report">Select reference images and enter a generation prompt.</pre>
    </div>
    <div class="panel">
      <div class="result-head"><div><div class="kicker">OUTPUT</div><h2>Generated video</h2></div><a class="download" id="videoDownload" href="#" hidden>DOWNLOAD MP4 ↗</a></div>
      <div class="preview"><div class="empty-preview" id="emptyPreview"><div class="empty-icon">▶</div><b>Your result will appear here</b><span>Video and synchronized audio are generated together.</span></div><video id="resultVideo" controls playsinline hidden></video></div>
      <div class="result-head" style="margin-top:16px"><h2 style="font-size:12px">Generated audio</h2><a class="download" id="audioDownload" href="#" hidden>DOWNLOAD WAV ↗</a></div>
      <audio id="resultAudio" controls hidden></audio>
      <pre class="report" id="result" hidden></pre>
    </div>
  </section>
</main>
<footer>H3 STUDIO · REF2VA IMAGE REFERENCE · LOCAL INFERENCE</footer>
</div>
<script>
const $=id=>document.getElementById(id);
let selected=[],polling=false,lastStarted=0,thumbUrls=[];
function persist(){for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])localStorage.setItem('ref2va.'+id,$(id).value)}
function restore(){for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength']){const v=localStorage.getItem('ref2va.'+id);if(v!==null)$(id).value=v}}
restore();
async function refreshRuntime(){try{const r=await fetch('/api/runtime',{cache:'no-store'}),m=await r.json();const gb=v=>v==null?'—':v.toFixed(1);$('ramUsage').textContent=gb(m.ram_used_gb)+' / '+gb(m.ram_total_gb)+' GB';$('vramUsage').textContent=gb(m.vram_used_gb)+' / '+gb(m.vram_total_gb)+' GB';$('gpuName').textContent=m.gpu||'CUDA unavailable'}catch(e){$('gpuName').textContent='Runtime metrics unavailable'}}
refreshRuntime();setInterval(refreshRuntime,2000);
for(const id of ['prompt','width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])$(id).addEventListener('change',persist);
function renderImages(){
 thumbUrls.forEach(url=>URL.revokeObjectURL(url));thumbUrls=[];
 $('previews').innerHTML='';
 selected.forEach((file,index)=>{
  const card=document.createElement('div');card.className='thumb';
  const media=document.createElement('div');media.className='thumb-media';
  const img=document.createElement('img');const url=URL.createObjectURL(file);thumbUrls.push(url);img.src=url;img.alt='Reference image '+(index+1);
  const badge=document.createElement('span');badge.className='thumb-index';badge.textContent=String(index+1);
  const remove=document.createElement('button');remove.className='thumb-remove';remove.type='button';remove.textContent='×';remove.title='Remove image '+(index+1);
  remove.onclick=()=>{selected.splice(index,1);renderImages()};
  const meta=document.createElement('div');meta.className='thumb-meta';
  const name=document.createElement('span');name.className='thumb-name';name.textContent=file.name;name.title=file.name;
  const dimensions=document.createElement('span');dimensions.className='thumb-dimensions';dimensions.textContent='Loading dimensions…';
  img.onload=()=>{dimensions.textContent=img.naturalWidth+' × '+img.naturalHeight+' · '+(file.size/1048576).toFixed(2)+' MB'};
  img.onerror=()=>{dimensions.textContent=(file.size/1048576).toFixed(2)+' MB'};
  media.append(img);card.append(media,badge,remove);meta.append(name,dimensions);card.append(meta);$('previews').append(card);
 });
 $('image-count').textContent=selected.length+' / 9 images';
 $('job-pill').textContent=selected.length?'IMAGES READY':'READY';
}
$('images').addEventListener('change',e=>{
 const incoming=Array.from(e.target.files||[]);
 for(const f of incoming){if(selected.length>=9)break;if(f.type.startsWith('image/'))selected.push(f)}
 e.target.value='';renderImages();
});
function setRunning(v){$('run').disabled=v;$('cancel').disabled=!v;$('job-pill').textContent=v?'RUNNING':'READY'}
function hhmmss(seconds){seconds=Math.max(0,Math.floor(seconds||0));const h=String(Math.floor(seconds/3600)).padStart(2,'0'),m=String(Math.floor(seconds%3600/60)).padStart(2,'0'),s=String(seconds%60).padStart(2,'0');return h+':'+m+':'+s}
async function refresh(){
 try{
  const r=await fetch('/api/state',{cache:'no-store'}),s=await r.json();
  $('stage').textContent=s.stage||s.status;$('job-pill').textContent=(s.status||'idle').toUpperCase();$('jobState').textContent=(s.status||'idle').toUpperCase();$('liveDot').className='dot'+(s.status==='running'||s.status==='cancelling'?' running':'');
  $('elapsed').textContent=hhmmss(s.elapsed_seconds);
  const total=s.total||0,done=s.completed||0,p=total?Math.min(100,done/total*100):0;
  const remaining=(done>0&&total>done)?(s.elapsed_seconds||0)*(total-done)/done:0;
  $('eta').textContent=(s.status==='completed')?'00:00:00':(done>0&&total>done?hhmmss(remaining):'Calculating…');
  $('progress').style.width=p+'%';$('blocks').textContent=done+' / '+total;$('percent').textContent=Math.round(p)+'%';
  if(s.status==='queued'||s.status==='running'||s.status==='cancelling'){setRunning(true);setTimeout(refresh,650);return}
  setRunning(false);
  if(s.result){$('report').textContent=JSON.stringify(s.result,null,2);$('emptyPreview').hidden=true;$('resultVideo').hidden=false;$('resultVideo').src='/api/video';$('resultAudio').hidden=false;$('resultAudio').src='/api/audio';$('videoDownload').href='/api/video';$('videoDownload').hidden=false;$('audioDownload').href='/api/audio';$('audioDownload').hidden=false}
  else if(s.error){$('report').textContent=JSON.stringify({status:'FAILED',error:s.error},null,2)}
  if(s.status==='completed')$('stage').textContent='Generation complete';
  if(s.status==='cancelled')$('stage').textContent='Generation cancelled';
 }catch(e){$('stage').textContent='Connection error'}
}
$('run').onclick=async()=>{
 if(!selected.length){alert('Select at least one reference image.');return}
 if(!$('prompt').value.trim()){alert('Enter a video-generation prompt.');return}
 persist();setRunning(true);$('report').textContent='Starting REF2VA…';
 const data=new FormData();data.append('prompt',$('prompt').value);
 for(const key of ['width','height','frames','fps','steps','seed','turbo_lora_path','turbo_lora_strength','mystic_lora_path','mystic_lora_strength'])data.append(key,$(key).value);
 selected.forEach(f=>data.append('images',f,f.name));
 try{const r=await fetch('/api/run',{method:'POST',body:data}),j=await r.json();if(!r.ok)throw new Error(j.error||'Could not start generation');refresh()}
 catch(e){setRunning(false);$('report').textContent=JSON.stringify({status:'FAILED',error:e.message},null,2)}
};
$('cancel').onclick=async()=>{await fetch('/api/cancel',{method:'POST'});$('stage').textContent='Cancelling at the next safe boundary…'};
</script></body></html>"""


def _run_generation(args: dict) -> None:
    global _pipeline
    started = time.perf_counter()
    pipeline = Ref2VAPipeline()
    with _lock:
        _pipeline = pipeline
        _state.update(
            status="running", stage="Starting REF2VA",
            completed=0, total=0, elapsed_seconds=0.0,
            result=None, error=None, video_path=None, audio_path=None,
            started=started,
        )

    def on_stage(value: str) -> None:
        with _lock:
            _state["stage"] = str(value)
            _state["elapsed_seconds"] = time.perf_counter() - started

    def on_progress(done: int, total: int) -> None:
        with _lock:
            _state["completed"] = int(done)
            _state["total"] = int(total)
            _state["elapsed_seconds"] = time.perf_counter() - started

    try:
        print(
            f"[REF2VA] Turbo LoRA: {args['turbo_lora_path'] or 'disabled'} "
            f"(strength={args['turbo_lora_strength']:g})",
            flush=True,
        )
        print(
            f"[REF2VA] Mystic REF2VA LoRA: {args['mystic_lora_path'] or 'disabled'} "
            f"(strength={args['mystic_lora_strength']:g})",
            flush=True,
        )
        pipeline.reset_cancel()
        result = pipeline.generate(
            prompt=args["prompt"],
            reference_images=args["images"],
            width=args["width"],
            height=args["height"],
            frames=args["frames"],
            fps=args["fps"],
            steps=args["steps"],
            seed=args["seed"],
            turbo_lora_path=args["turbo_lora_path"],
            turbo_lora_strength=args["turbo_lora_strength"],
            mystic_lora_path=args["mystic_lora_path"],
            mystic_lora_strength=args["mystic_lora_strength"],
            progress_callback=on_progress,
            stage_callback=on_stage,
        )
        elapsed = time.perf_counter() - started
        compact = {
            "status": "PASS",
            "task": "REF2VA · text + reference images → video + audio",
            "dimensions": f'{result["width"]}x{result["height"]}',
            "frames": result["frames"],
            "fps": result["fps"],
            "steps": result["steps"],
            "seed": result["seed"],
            "lora": result["lora"],
            "reference_count": result["reference_count"],
            "reference_latent_shapes": result["reference_latent_shapes"],
            "qwen_conditioning_shape": result["qwen"]["conditioning_shape"],
            "qwen_modality_rows": result["qwen"]["modality_rows"],
            "attention_backend": result["attention_backend"],
            "video_attention_budget": result["video_attention_budget"],
            "sampler_seconds": result["elapsed_seconds"],
            "wall_seconds": round(elapsed, 2),
            "video_latent_shape": result["video_latent_shape"],
            "audio_latent_shape": result["audio_latent_shape"],
            "memory": result["memory"],
        }
        with _lock:
            _state.update(
                status="completed", stage="Generation complete",
                completed=max(_state["completed"], _state["total"]),
                elapsed_seconds=elapsed, result=compact,
                video_path=result["video_path"], audio_path=result["audio_path"],
            )
    except Exception as exc:
        cancelled = type(exc).__name__ == "GenerationCancelled"
        with _lock:
            _state.update(
                status="cancelled" if cancelled else "error",
                stage="Generation cancelled" if cancelled else "Generation failed",
                error=None if cancelled else f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.perf_counter() - started,
            )
    finally:
        try:
            pipeline.close()
        except Exception:
            pass
        with _lock:
            _pipeline = None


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
    return jsonify({"cuda": available, "ram_used_gb": ram_used_gb, "ram_total_gb": ram_total_gb,
                    "vram_used_gb": vram_used_gb, "vram_total_gb": vram_total_gb,
                    "gpu": torch.cuda.get_device_name(0) if available else None,
                    "capability": list(torch.cuda.get_device_capability(0)) if available else None,
                    "attention_backend": "Kitchen INT8 sparse 64Q x 32KV", "video_attention_budget": 0.30})


@app.get("/api/state")
def state():
    with _lock:
        result = dict(_state)
        if result["started"] is not None and result["status"] in {"running", "cancelling"}:
            result["elapsed_seconds"] = time.perf_counter() - result["started"]
        result.pop("started", None)
    return jsonify(result)


@app.post("/api/run")
def run():
    with _lock:
        if _state["status"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A REF2VA generation is already running."}), 409
    try:
        prompt = str(request.form.get("prompt", "")).strip()
        width = int(request.form.get("width", 256))
        height = int(request.form.get("height", 256))
        frames = int(request.form.get("frames", 5))
        fps = float(request.form.get("fps", 24))
        steps = int(request.form.get("steps", 4))
        seed = int(request.form.get("seed", 42))
        turbo_lora_path = str(request.form.get("turbo_lora_path", "")).strip() or None
        turbo_lora_strength = float(request.form.get("turbo_lora_strength", 1.0))
        mystic_lora_path = str(request.form.get("mystic_lora_path", "")).strip() or None
        mystic_lora_strength = float(request.form.get("mystic_lora_strength", 1.0))
        for label, strength in (
            ("Turbo", turbo_lora_strength),
            ("Mystic", mystic_lora_strength),
        ):
            if not math.isfinite(strength) or not 0 <= strength <= 4:
                raise ValueError(f"{label} LoRA strength must be between 0 and 4.")
        uploads = request.files.getlist("images")
        if not prompt:
            raise ValueError("Enter a video-generation prompt.")
        if not 1 <= len(uploads) <= 9:
            raise ValueError("Select between 1 and 9 reference images.")
        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError("Width and height must be multiples of 32.")
        if frames < 5 or (frames - 5) % 17:
            raise ValueError("Frames must be 5 + 17*n (5, 22, 39, ...).")
        if not math.isfinite(fps) or fps <= 0 or steps < 1 or seed < 0:
            raise ValueError("FPS and steps must be positive; seed must be non-negative.")
        images = []
        for upload in uploads:
            try:
                with Image.open(upload.stream) as source:
                    images.append(source.convert("RGB").copy())
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"Invalid reference image: {upload.filename}") from exc
        args = {
            "prompt": prompt, "width": width, "height": height,
            "frames": frames, "fps": fps, "steps": steps,
            "seed": seed, "images": images,
            "turbo_lora_path": turbo_lora_path,
            "turbo_lora_strength": turbo_lora_strength,
            "mystic_lora_path": mystic_lora_path,
            "mystic_lora_strength": mystic_lora_strength,
        }
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    with _lock:
        if _state["status"] in {"queued", "running", "cancelling"}:
            return jsonify({"error": "A REF2VA generation is already running."}), 409
        _state.update(
            status="queued", stage="Queued · waiting for generation worker",
            completed=0, total=0, elapsed_seconds=0.0,
            result=None, error=None, video_path=None, audio_path=None,
            started=None,
        )
        thread = threading.Thread(target=_run_generation, args=(args,), daemon=True)
        thread.start()
    return jsonify({"status": "queued"})


@app.post("/api/cancel")
def cancel():
    global _pipeline
    with _lock:
        if _state["status"] != "running" or _pipeline is None:
            return jsonify({"status": _state["status"]}), 409
        _state["status"] = "cancelling"
        _state["stage"] = "Cancelling at the next safe boundary"
        pipeline = _pipeline
    pipeline.cancel()
    return jsonify({"status": "cancelling"})


@app.get("/api/video")
def video():
    path = _state.get("video_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated video is available."}), 404
    return send_file(path, mimetype="video/mp4", conditional=True)


@app.get("/api/audio")
def audio():
    path = _state.get("audio_path")
    if not path or not Path(path).is_file():
        return jsonify({"error": "No generated audio is available."}), 404
    return send_file(path, mimetype="audio/wav", conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7869, debug=False, threaded=True)
