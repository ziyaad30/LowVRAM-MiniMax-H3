const $=id=>document.getElementById(id);
let runtimeReady=false;
function fileLabel(item){
  if(!item||!item.configured)return "Not configured";
  if(!item.exists)return "Not found";
  if(item.compatible===false&&item.reason)return "Found · loader port pending";
  return "Found · "+(item.size_bytes/1073741824).toFixed(2)+" GiB";
}
function formatTime(seconds){
  seconds=Math.max(0,Math.floor(seconds||0));
  const h=String(Math.floor(seconds/3600)).padStart(2,"0");
  const m=String(Math.floor((seconds%3600)/60)).padStart(2,"0");
  const s=String(seconds%60).padStart(2,"0");
  return h+":"+m+":"+s;
}
function showResult(result){
  if(!result||!result.video_url||!result.audio_url){$("result-links").hidden=true;return;}
  $("video-link").href=result.video_url;
  $("audio-link").href=result.audio_url;
  $("result-links").hidden=false;
}
async function refreshStatus(){
  try{
    const response=await fetch("/api/status",{cache:"no-store"});
    if(!response.ok)throw new Error("HTTP "+response.status);
    const data=await response.json();
    const t=data.torch||{};
    $("runtime").textContent=t.available?"PyTorch "+t.version:"PyTorch unavailable";
    $("gpu").textContent=t.gpu_name||((data.nvidia_smi||{}).summary||[])[0]||"Not detected";
    $("cuda").textContent=t.cuda_available?"Available":"Unavailable";
    const mib=1024*1024;
    $("vram").textContent=t.cuda_available?((t.vram_allocated_bytes||0)/mib).toFixed(0)+" / "+((t.vram_total_bytes||0)/mib).toFixed(0)+" MiB":"—";
    $("model").textContent=fileLabel(data.model);
    $("qwen").textContent=fileLabel(data.qwen);
    $("projection").textContent=fileLabel(data.clip_projection);
    $("video-vae").textContent=fileLabel(data.video_vae);
    $("audio-vae").textContent=fileLabel(data.audio_vae);
    $("llama").textContent=data.llama_cpp&&data.llama_cpp.layer_output_available?"Layer output API ready":"Custom binding missing";
    $("ffmpeg").textContent=data.ffmpeg&&data.ffmpeg.available?"Available":"Not found";
    runtimeReady=!!data.inference_ready;
    $("generate").disabled=!runtimeReady;
    $("generate").textContent=runtimeReady?"Generate video + audio":"Complete system setup first";
    $("detail").textContent=data.inference_note||"Diagnostics ready.";
    if(data.job)renderJob(data.job);
  }catch(error){$("detail").textContent="Could not load diagnostics: "+error.message;}
}
function renderJob(job){
  $("job-state").textContent=(job.state||"idle").toUpperCase();
  $("elapsed").textContent=formatTime(job.elapsed_seconds);
  const total=job.total||0, done=job.progress||0;
  $("progress").value=total?Math.min(100,done/total*100):0;
  $("progress-detail").textContent=total?("Transformer blocks "+done+" / "+total):"Generation progress will appear here.";
  const busy=["queued","running","cancelling"].includes(job.state);
  $("generate").disabled=busy||!runtimeReady;
  $("generate").textContent=job.state==="cancelling"?"Cancelling…":(busy?"Generating…":(runtimeReady?"Generate video + audio":"Complete system setup first"));
  $("cancel").disabled=!busy;
  if(job.state==="error")$("progress-detail").textContent=job.error||"Generation failed.";
  if(job.state==="cancelled")$("progress-detail").textContent="Generation cancelled at a safe block boundary.";
  if(job.state==="completed"){
    $("progress").value=100;
    const mem=job.result?.memory||{};
    const sampler=mem.sampler_cuda||{};
    const vae=mem.video_vae_cuda||{};
    const host=mem.sampler_host||{};
    const peakGpu=sampler.peak_allocated_mib!=null?sampler.peak_allocated_mib.toFixed(0)+" MiB":"n/a";
    const peakVae=vae.peak_allocated_mib!=null?vae.peak_allocated_mib.toFixed(0)+" MiB":"n/a";
    const peakRam=host.process_rss_mib!=null?host.process_rss_mib.toFixed(0)+" MiB":"n/a";
    $("progress-detail").textContent="Completed · sampler peak VRAM "+peakGpu+" · video VAE peak VRAM "+peakVae+" · process RAM "+peakRam+".";
    showResult(job.result);
  }else if(job.state!=="completed"){$("result-links").hidden=true;}
}
async function startGeneration(){
  const payload={};
  ["prompt","width","height","frames","fps","steps","seed","video_shift","audio_shift","sampler"].forEach(id=>{
    const el=$(id);payload[id]=el.type==="number"?Number(el.value):el.value;
  });
  $("generate").disabled=true;
  $("generate").textContent="Starting…";
  $("progress-detail").textContent="Starting model and prompt conditioning…";
  $("result-links").hidden=true;
  try{
    const response=await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const data=await response.json();
    if(!response.ok)throw new Error(data.error||"Could not start generation.");
    $("job-state").textContent="QUEUED";
    await refreshJob();
  }catch(error){$("progress-detail").textContent=error.message;refreshStatus();}
}
async function refreshJob(){
  try{
    const response=await fetch("/api/job",{cache:"no-store"});
    if(response.ok)renderJob(await response.json());
  }catch(_){}
}
async function cancelGeneration(){
  $("cancel").disabled=true;
  try{
    const response=await fetch("/api/cancel",{method:"POST"});
    const data=await response.json();
    $("progress-detail").textContent=data.accepted?"Cancellation requested; the active safe stage will finish first.":(data.error||"No active job.");
  }catch(error){$("progress-detail").textContent=error.message;}
}
$("generate").addEventListener("click",startGeneration);
$("cancel").addEventListener("click",cancelGeneration);
$("refresh").addEventListener("click",refreshStatus);
refreshStatus();
setInterval(()=>{refreshJob();},1000);
