"""Isolated MiniMax-H3 T8 block-cache experiment.

Run this instead of beta_app.py. It reuses the existing beta UI/pipeline but
installs the experimental cache only in this Python process.
"""
from __future__ import annotations

from flask import jsonify, request

from beta_app import app
from engine.h3_engine import H3InferenceEngine
from engine.t8_blockcache_test import install_t8_patch

CACHE = install_t8_patch(H3InferenceEngine)


def _as_bool(value, default=True):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@app.before_request
def configure_t8_for_new_generation():
    if request.path != "/api/generate":
        return None

    values = request.form if request.mimetype == "multipart/form-data" else (
        request.get_json(silent=True) or {}
    )
    try:
        enabled = _as_bool(values.get("t8_enabled"), True)
        threshold = float(values.get("t8_threshold", 1.0))
        max_hits = int(values.get("t8_max_hits", 1))
        if not 0.01 <= threshold <= 2.0:
            raise ValueError("T8 threshold must be between 0.01 and 2.0.")
        if not 1 <= max_hits <= 4:
            raise ValueError("T8 maximum consecutive hits must be between 1 and 4.")
        CACHE.reset(
            enabled=enabled,
            threshold=threshold,
            max_consecutive_hits=max_hits,
        )
        print(
            f"[T8 TEST] enabled={enabled} threshold={threshold:.3f} "
            f"max_consecutive_hits={max_hits}; cache reset for this generation.",
            flush=True,
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return None


@app.get("/api/t8-cache")
def t8_cache_status():
    return jsonify(CACHE.summary())


@app.after_request
def inject_t8_test_controls(response):
    if request.path != "/" or "text/html" not in response.content_type:
        return response

    html = response.get_data(as_text=True)
    html = html.replace("LowVRAM MiniMax H3 · LoRA Beta", "LowVRAM MiniMax H3 · T8 BlockCache Test")
    controls = """
<div class="field full" style="border:1px solid #475569;border-radius:10px;padding:12px;margin-top:8px">
  <label class="check-label"><input id="t8-enabled" type="checkbox" checked>
    Enable experimental T8 block cache</label>
  <small class="helper-text">Uncheck for a normal full-block baseline run. Cache resets for every generation.</small>
  <div class="settings-grid" style="margin-top:10px">
    <div class="field"><label for="t8-threshold">Residual threshold</label>
      <input id="t8-threshold" type="number" value="1.0" min="0.01" max="2.0" step="0.05"></div>
    <div class="field"><label for="t8-max-hits">Max consecutive cache hits</label>
      <input id="t8-max-hits" type="number" value="1" min="1" max="4" step="1"></div>
  </div>
  <small class="helper-text">Higher threshold = more skips but greater approximation risk. CPU cache; no extra VRAM allocation.</small>
</div>
"""
    html = html.replace('<div class="generation-actions">', controls + '\n<div class="generation-actions">', 1)
    image_preview = """
<div id="t8-reference-preview-wrap" hidden style="margin-top:10px;display:flex;align-items:flex-start;gap:12px;flex-wrap:wrap">
  <img id="t8-reference-preview" alt="Selected reference image preview" style="display:block;max-width:260px;max-height:180px;object-fit:contain;border:1px solid #475569;border-radius:8px">
  <button id="t8-remove-reference" type="button" class="cancel-button" style="align-self:flex-start">Remove image</button>
</div>
"""
    html = html.replace(
        '<small id="image-note" class="helper-text">No image selected · Text-to-video mode</small>',
        '<small id="image-note" class="helper-text">No image selected · Text-to-video mode</small>' + image_preview,
        1,
    )
    cache_panel = """
<div class="log-heading" style="margin-top:14px">T8 CACHE TELEMETRY</div>
<div id="t8-cache-telemetry" class="config-status">Waiting for generation…</div>
"""
    html = html.replace(
        '<div class="log-heading">ACTIVITY LOG</div>',
        cache_panel + '<div class="log-heading">ACTIVITY LOG</div>',
        1,
    )
    script = r"""
<script>
(() => {
  const originalFetch = window.fetch.bind(window);
  window.fetch = (input, init = {}) => {
    if (String(input).includes("/api/generate") && init.body) {
      const enabled = document.getElementById("t8-enabled")?.checked ?? true;
      const threshold = document.getElementById("t8-threshold")?.value ?? "1.0";
      const maxHits = document.getElementById("t8-max-hits")?.value ?? "1";
      if (init.body instanceof FormData) {
        init.body.set("t8_enabled", String(enabled));
        init.body.set("t8_threshold", String(threshold));
        init.body.set("t8_max_hits", String(maxHits));
      } else if (typeof init.body === "string") {
        const payload = JSON.parse(init.body);
        payload.t8_enabled = enabled;
        payload.t8_threshold = Number(threshold);
        payload.t8_max_hits = Number(maxHits);
        init.body = JSON.stringify(payload);
      }
    }
    return originalFetch(input, init);
  };
  async function updateT8() {
    try {
      const response = await originalFetch("/api/t8-cache", {cache:"no-store"});
      const d = await response.json();
      const el = document.getElementById("t8-cache-telemetry");
      if (!el) return;
      const a = d.last_audio_score == null ? "—" : d.last_audio_score.toFixed(4);
      const v = d.last_video_score == null ? "—" : d.last_video_score.toFixed(4);
      el.textContent = (d.enabled ? "ON" : "OFF") +
        " · Hits " + d.hits + " · Full forwards " + d.full_forwards +
        " · Blocks skipped " + d.skipped_blocks +
        " · Audio score " + a + " · Video score " + v +
        " · Cached tail " + d.cached_tail_mib + " MiB · Last decision " + d.last_decision;
    } catch (_) {}
  }
  const referenceInput = document.getElementById("image");
  const referenceNote = document.getElementById("image-note");
  const referenceWrap = document.getElementById("t8-reference-preview-wrap");
  const referencePreview = document.getElementById("t8-reference-preview");
  const removeReference = document.getElementById("t8-remove-reference");
  let referencePreviewUrl = null;
  function clearReferenceImage() {
    if (referencePreviewUrl) URL.revokeObjectURL(referencePreviewUrl);
    referencePreviewUrl = null;
    if (referenceInput) referenceInput.value = "";
    if (referencePreview) referencePreview.removeAttribute("src");
    if (referenceWrap) referenceWrap.hidden = true;
    if (referenceNote) referenceNote.textContent = "No image selected · Text-to-video mode";
  }
  referenceInput?.addEventListener("change", () => {
    if (referencePreviewUrl) URL.revokeObjectURL(referencePreviewUrl);
    referencePreviewUrl = null;
    const file = referenceInput.files && referenceInput.files[0];
    if (!file) {
      clearReferenceImage();
      return;
    }
    referencePreviewUrl = URL.createObjectURL(file);
    referencePreview.src = referencePreviewUrl;
    referenceWrap.hidden = false;
    referenceNote.textContent = file.name + " · Image-to-video mode";
  });
  removeReference?.addEventListener("click", clearReferenceImage);
  updateT8();
  setInterval(updateT8, 1000);
})();
</script>
"""
    html = html.replace("</body>", script + "\n</body>", 1)
    response.set_data(html)
    return response


if __name__ == "__main__":
    from management.settings import SETTINGS
    app.run(host=SETTINGS.host, port=7862, debug=False, threaded=True)
