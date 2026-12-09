"""MiniMax H3 REF2VA checkpoint investigation tool.

This is a checkpoint-only investigation tool. The current loader is FL2VA-derived;
this app compares the candidate GGUF with that structural contract and the official
MiniMax-H3 REF2VA architecture. It does not treat a layout match as variant proof.
Run: python debug_test_ref2va_app.py
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

from engine.h3_stream_linear import GGUF
from engine.model import StandaloneH3Model

app = Flask(__name__)
_lock = threading.Lock()
_state = {"status": "idle", "stage": "Ready", "result": None, "error": None}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H3 · REF2VA Checkpoint Test</title>
<style>
:root{color-scheme:dark;--bg:#090c12;--panel:#121925;--line:#293548;--text:#edf2fa;--muted:#8996aa;--pink:#ee69b5;--green:#70d9a8}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% 0,#302039 0,transparent 34%),var(--bg);color:var(--text);font:14px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:940px;margin:48px auto;padding:0 20px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:24px;margin-bottom:16px}
header{display:flex;align-items:center;gap:13px;margin-bottom:24px}.logo{width:44px;height:44px;border-radius:12px;background:#292039;border:1px solid #69456b;color:#ff9bd0;display:grid;place-items:center;font-weight:900;font-size:18px}
h1{font-size:21px;margin:0}h2{font-size:13px;margin:0 0 12px;letter-spacing:.8px}.muted{color:var(--muted);font-size:12px}
.notice{padding:12px 14px;border:1px solid #5a4930;background:#211b12;color:#e6c995;border-radius:10px;margin:15px 0;font-size:12px}
label{display:block;color:#b8c3d4;font-size:10px;font-weight:800;letter-spacing:.8px;margin:15px 0 6px}
input{width:100%;background:#090e16;border:1px solid #344258;color:var(--text);border-radius:9px;padding:12px;font:13px Consolas,monospace}
button{margin-top:15px;background:linear-gradient(100deg,#dc559f,#f18ac4);color:#240d1c;border:0;border-radius:9px;padding:12px 18px;font-weight:900;cursor:pointer}
button:disabled{opacity:.45;cursor:wait}.stage{color:var(--pink);font-size:12px;margin-left:12px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#080d14;border:1px solid #273346;border-radius:10px;padding:15px;font:12px/1.55 Consolas,monospace;color:#dce5f2;min-height:90px}
footer{color:#697589;text-align:center;font-size:10px;margin:20px}
</style></head><body><main>
<header><div class="logo">H3</div><div><h1>REF2VA · Checkpoint investigation</h1><div class="muted">Stage 1 · GGUF fingerprint and official-architecture comparison</div></div></header>
<section class="panel">
<h2>CHECKPOINT</h2><div class="muted">Enter the full path to the REF2VA GGUF. This test opens it read-only and inspects its tensor inventory; it does not load the model onto CUDA or generate anything.</div>
<div class="notice"><b>Important:</b> the current branch's sampler is FL2VA-specific. A passing FL2VA tensor signature is not proof of REF2VA support. This first test establishes what the candidate checkpoint actually contains before any LoRA or generation work.</div>
<label for="path">GGUF FILE PATH</label><input id="path" spellcheck="false" placeholder="C:\\...\\checkpoint.gguf">
<button id="run">INSPECT CHECKPOINT</button><span class="stage" id="stage">Ready</span>
</section>
<section class="panel"><h2>COMPACT TEST RESULT</h2><pre id="result">No checkpoint inspected yet.</pre><details style="margin-top:12px"><summary class="muted" style="cursor:pointer">Full diagnostic details</summary><pre id="details">Run an inspection to populate details.</pre></details></section>
<footer>Separate diagnostic · does not modify proto_app.py or production files · no intermediate tensor/latent files</footer>
</main>
<script>
const pathEl=document.getElementById('path'),run=document.getElementById('run'),stage=document.getElementById('stage'),out=document.getElementById('result');
const saved=localStorage.getItem('h3_ref2va_checkpoint_path');pathEl.value=saved||'C:\\Users\\User\\PycharmProjects\\pythonProject\\models\\diffusion_models\\minimax_h3_ref2va_pruned-Q3_K.gguf';
pathEl.addEventListener('input',()=>localStorage.setItem('h3_ref2va_checkpoint_path',pathEl.value));
function compactResult(r){
 const h=r.published_gguf_identity||{},p=r.model_load_preflight||{},l=r.engine_layout||{},s=r.shape_contract||{};
 return {status:r.status,checkpoint:r.file,size_gb:r.size_gb,tensors:r.tensor_count,blocks:r.detected_block_count,
 engine_layout:l.matches_current_engine_contract?"PASS":"FAIL",loader_preflight:p.status||"N/A",
 sampling_executed:p.sampling_executed??false,
 published_ref2va_hash:h.matches_published_ref2va_q3_k===true?"MATCH":(h.status||"NOT_CHECKED"),
 sha256:h.actual_sha256||null,shape_mismatches:s.mismatch_count??null,verdict:r.ref2va_verdict};
}
async function refresh(){
 try{
  const r=await fetch('/api/state',{cache:'no-store'}),s=await r.json();
  stage.textContent=s.stage||s.status;
  if(s.status==='running'){setTimeout(refresh,500);return;}
  run.disabled=false;
  if(s.result){
   out.textContent=JSON.stringify(compactResult(s.result),null,2);
   document.getElementById("details").textContent=JSON.stringify(s.result,null,2);
  }else if(s.error){
   out.textContent=JSON.stringify({status:'FAILED',error:s.error},null,2);
  }
 }catch(e){stage.textContent='Status unavailable';}
}
run.onclick=async()=>{const p=pathEl.value.trim();if(!p){out.textContent='Enter the GGUF path.';return;}run.disabled=true;out.textContent='Inspecting GGUF header and tensor inventory…';stage.textContent='Starting';try{const r=await fetch('/api/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:p})});const d=await r.json();if(!r.ok)throw Error(d.error||'Could not start inspection');refresh();}catch(e){run.disabled=false;out.textContent=e.message;stage.textContent='Failed';}};
</script></body></html>"""


def inspect_checkpoint(path_text: str) -> dict:
    path = Path(path_text).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    if path.suffix.lower() != ".gguf":
        raise ValueError("Select a .gguf checkpoint.")
    size = path.stat().st_size
    gguf = GGUF(str(path))
    try:
        tensors = gguf.tensors
        type_counts = Counter(str(t.ggml_type) for t in tensors.values())
        block_ids = set()
        for name in tensors:
            match = re.match(r"(?:blocks|transformer_blocks)\.(\d+)\.", name)
            if match:
                block_ids.add(int(match.group(1)))
        names = set(tensors)
        fl2va_markers = {
            "adaln_t_table", "rope.inv_freq", "condition_proj.weight",
            "video_patch_proj.weight", "audio_patch_proj.weight",
            "final_layer.video_out.weight", "final_layer.audio_out.weight",
        }
        marker_hits = sorted(names & fl2va_markers)
        required = [
            "adaln_t_table", "rope.inv_freq", "condition_proj.weight",
            "condition_proj.bias", "token_refiner.final_norm.weight",
            "video_patch_proj.weight", "video_patch_proj.bias",
            "audio_patch_proj.weight", "audio_patch_proj.bias",
            "final_layer.norm.weight", "final_layer.adaln_proj.linear.weight",
            "final_layer.adaln_proj.linear.bias", "final_layer.video_out.weight",
            "final_layer.video_out.bias", "final_layer.audio_out.weight",
            "final_layer.audio_out.bias",
        ]
        missing_global = [name for name in required if name not in names]
        block_prefix = "blocks."
        block_required = ("norm1.weight", "norm2.weight", "attn.q_norm.weight",
                          "attn.k_norm.weight", "attn.qkv_proj.weight",
                          "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight",
                          "adaln_proj.linear.weight", "adaln_proj.linear.bias")
        missing_blocks = 0
        if block_ids:
            for idx in range(max(block_ids) + 1):
                prefix = f"{block_prefix}{idx}."
                if any(prefix + suffix not in names for suffix in block_required):
                    missing_blocks += 1
        fl2va_contract = not missing_global and block_ids == set(range(50)) and missing_blocks == 0
        expected_shapes = {
            "adaln_t_table": (8, 1025), "rope.inv_freq": (16,),
            "condition_proj.weight": (5120, 5376), "condition_proj.bias": (5376,),
            "video_patch_proj.weight": (96, 5376), "video_patch_proj.bias": (5376,),
            "audio_patch_proj.weight": (32, 5376), "audio_patch_proj.bias": (5376,),
            "final_layer.norm.weight": (5376,),
            "final_layer.video_out.weight": (5376, 96), "final_layer.video_out.bias": (96,),
            "final_layer.audio_out.weight": (5376, 32), "final_layer.audio_out.bias": (32,),
        }
        shape_mismatches = []
        shape_report = {}
        for tensor_name, expected_shape in expected_shapes.items():
            actual_shape = tuple(tensors[tensor_name].dims) if tensor_name in tensors else None
            shape_report[tensor_name] = {"actual": actual_shape, "expected": expected_shape, "match": actual_shape == expected_shape}
            if actual_shape != expected_shape:
                shape_mismatches.append(tensor_name)
        block_shapes = {"norm1.weight": (5376,), "norm2.weight": (5376,), "attn.q_norm.weight": (128,), "attn.k_norm.weight": (128,), "attn.qkv_proj.weight": (5376, 21504), "attn.out_proj.weight": (7168, 5376), "mlp.fc1.weight": (5376, 28672), "mlp.fc2.weight": (14336, 5376), "adaln_proj.linear.weight": (8, 96768), "adaln_proj.linear.bias": (96768,)}
        for block_index in range(50):
            for suffix, expected_shape in block_shapes.items():
                tensor_name = f"blocks.{block_index}.{suffix}"
                actual_shape = tuple(tensors[tensor_name].dims) if tensor_name in tensors else None
                if actual_shape != expected_shape:
                    shape_mismatches.append(tensor_name)
        refiner_shapes = {k: v for k, v in block_shapes.items() if not k.startswith("adaln_proj")}
        for block_index in range(2):
            for suffix, expected_shape in refiner_shapes.items():
                tensor_name = f"token_refiner.blocks.{block_index}.{suffix}"
                actual_shape = tuple(tensors[tensor_name].dims) if tensor_name in tensors else None
                if actual_shape != expected_shape:
                    shape_mismatches.append(tensor_name)
        
        # Official MiniMax release check: FL2VA and Ref2VA use the same named
        # parameter schema. Tensor names/shapes cannot identify which variant's
        # learned weights were converted into this GGUF.
        literal_name_hits = sorted(
            n for n in names
            if any(k in n.lower() for k in ("reference", "image", "vision", "ref2va"))
        )
        known_global = set(required)
        known_block_names = {
            f"blocks.{idx}.{suffix}"
            for idx in range(50) for suffix in block_required
        }
        known_refiner_names = {
            f"token_refiner.blocks.{idx}.{suffix}"
            for idx in range(2) for suffix in block_required
            if not suffix.startswith("adaln_proj")
        } | {"token_refiner.final_norm.weight"}
        known_names = known_global | known_block_names | known_refiner_names
        extra_names = sorted(names - known_names)
        prefix_counts = Counter(
            name.split(".", 1)[0] if "." in name else "<global>"
            for name in names
        )
        return {
            "status": "INSPECTED",
            "file": path.name,
            "size_gb": round(size / (1024 ** 3), 3),
            "gguf_version": gguf.version,
            "tensor_count": gguf.tensor_count,
            "metadata_count": gguf.metadata_count,
            "tensor_types": dict(sorted(type_counts.items())),
            "detected_block_count": len(block_ids),
            "block_index_range": [min(block_ids), max(block_ids)] if block_ids else None,
            "engine_layout": {
                "matches_current_engine_contract": fl2va_contract,
                "global_required_tensors_missing": len(missing_global),
                "incomplete_blocks": missing_blocks,
                "signature_markers_found": marker_hits,
                "missing_global_preview": missing_global[:8],
                "note": "This is a structural match to the current FL2VA-derived GGUF loader contract, not a task-variant identity check.",
            },
            "tensor_inventory": {
                "prefix_counts": dict(sorted(prefix_counts.items())),
                "unclassified_tensor_count": len(extra_names),
                "unclassified_tensor_preview": extra_names[:24],
                "literal_reference_image_name_hits": literal_name_hits[:24],
                "literal_name_hits_are_not_variant_evidence": True,
            },
            "shape_contract": {
                "matches_current_engine_dimensions": not shape_mismatches and block_ids == set(range(50)),
                "mismatch_count": len(shape_mismatches),
                "mismatch_preview": shape_mismatches[:12],
                "global_shapes": shape_report,
            },
            "official_minimax_ref2va_reference": {
                "source": "MiniMax-AI/MiniMax-H3, Ref2VA/transformer/config.json",
                "model_class": "MiniMaxH3DiTModel",
                "hidden_size": 5376,
                "num_layers": 50,
                "token_refiner_num_layers": 2,
                "num_attention_heads": 56,
                "attention_head_dim": 128,
                "ffn_hidden_size": 14336,
                "latents_dim": 24,
                "audio_latents_dim": 32,
                "patch_size": [1, 2, 2],
                "text_dim": 5120,
                "timestep_input_dim": 256,
                "adaln_out_features": 96768,
                "final_adaln_out_features": 10752,
                "rope_inv_freq_len": 16,
                "supported_references": {
                    "images_max": 9,
                    "videos_max": 3,
                    "audio_max": 3,
                    "mixed_files_max": 12,
                },
            },
            "official_variant_identity": {
                "status": "UNVERIFIED",
                "original_hf_ref2va_tensor_keys": 535,
                "original_hf_fl2va_tensor_keys": 535,
                "original_hf_key_sets_identical": True,
                "reason": "The official FL2VA and Ref2VA safetensors indexes have identical parameter names. Variant identity is in the learned weight values/partition, not a unique tensor-name prefix. This 532-tensor pruned GGUF layout cannot be variant-certified by names or dimensions.",
                "filename_contains_ref2va_hint": "ref2va" in path.name.lower(),
                "filename_is_not_cryptographic_proof": True,
            },
            "ref2va_verdict": "UNVERIFIED_VARIANT_WEIGHTS",
            "next_step": "Implement the official Ref2VA conditioning path separately: Qwen3-VL multimodal presentation plus VAE reference rows for images/videos/audio, packed before target audio/video rows. Do not treat the FL2VA keyframe path as equivalent.",
            "note": "A successful current-loader preflight proves only that block descriptors can be constructed. It does not prove that these are the Ref2VA learned weights or that Ref2VA conditioning is implemented.",
        }
    finally:
        gguf.close()



_KNOWN_REF2VA_GGUF_SHA256 = "1e93db3b88177c2ea459bcc86bed45c98e60dd39447306ce65680b590045559"
_KNOWN_REF2VA_GGUF_NAME = "minimax_h3_ref2va_pruned-Q3_K.gguf"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    total = path.stat().st_size
    processed = 0
    next_report = 512 * 1024 * 1024
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(16 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            processed += len(chunk)
            if processed >= next_report:
                with _lock:
                    _state.update(
                        stage=f"Verifying published REF2VA file hash · {processed // (1024 * 1024)} / {total // (1024 * 1024)} MiB"
                    )
                next_report += 512 * 1024 * 1024
    return digest.hexdigest()


def _worker(path: str):
    try:
        result = inspect_checkpoint(path)
        try:
            model = StandaloneH3Model(path)
            try:
                result["model_load_preflight"] = {
                    "status": "PASSED",
                    "loaded_block_descriptors": len(model.blocks),
                    "checkpoint_tensor_count": model.gguf.tensor_count,
                    "sampling_executed": False,
                    "note": "Current FL2VA loader constructed all streamed block descriptors. This validates descriptor construction only; it does not identify the learned variant or implement REF2VA conditioning.",
                }
            finally:
                model.close()
        except Exception as preflight_error:
            result["model_load_preflight"] = {
                "status": "FAILED",
                "error": f"{type(preflight_error).__name__}: {preflight_error}",
                "sampling_executed": False,
            }

        if Path(path).name.lower() == _KNOWN_REF2VA_GGUF_NAME.lower():
            with _lock:
                _state.update(stage="Verifying published REF2VA GGUF file identity")
            actual_sha256 = _sha256_file(Path(path))
            hash_matches = actual_sha256.strip().lower() == _KNOWN_REF2VA_GGUF_SHA256.strip().lower()
            result["published_gguf_identity"] = {
                "status": "MATCH" if hash_matches else "MISMATCH",
                "source": "unsloth/MiniMax-H3-GGUF",
                "expected_sha256": _KNOWN_REF2VA_GGUF_SHA256,
                "actual_sha256": actual_sha256,
                "matches_published_ref2va_q3_k": hash_matches,
                "note": "A matching hash verifies this exact published community Ref2VA Q3_K GGUF file; it does not make the GGUF an official MiniMax release.",
            }
            if hash_matches:
                result["ref2va_verdict"] = "PUBLISHED_COMMUNITY_REF2VA_Q3_K_MATCH"
        else:
            result["published_gguf_identity"] = {
                "status": "NOT_CHECKED",
                "note": "Automatic source-hash verification is configured for the known minimax_h3_ref2va_pruned-Q3_K.gguf filename only.",
            }
        with _lock:
            _state.update(status="complete", stage="Inspection complete", result=result, error=None)
    except Exception as exc:
        with _lock:
            _state.update(status="error", stage="Inspection failed", result=None,
                          error=f"{type(exc).__name__}: {exc}")


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/state")
def state():
    with _lock:
        return jsonify(dict(_state))


@app.post("/api/inspect")
def inspect():
    data = request.get_json(silent=True) or {}
    path = str(data.get("path", "")).strip()
    if not path:
        return jsonify({"error": "GGUF path is required."}), 400
    with _lock:
        if _state["status"] == "running":
            return jsonify({"error": "An inspection is already running."}), 409
        _state.update(status="running", stage="Reading GGUF tensor inventory",
                      result=None, error=None)
    threading.Thread(target=_worker, args=(path,), daemon=True,
                     name="h3-ref2va-checkpoint-inspection").start()
    return jsonify({"status": "running"}), 202


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7867, debug=False, threaded=True)
