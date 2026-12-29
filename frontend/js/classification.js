/* Image classification inference view controller */
(function () {
  let selectedFile = null;

  async function load() {
    const select = document.getElementById("classifyModelSelect");
    try {
      const data = await window.API.get("/api/models");
      const models = data.models || [];
      if (!models.length) {
        select.innerHTML = `<option value="">No trained models available</option>`;
        document.getElementById("btnClassify").disabled = true;
        return;
      }
      select.innerHTML = models
        .map((m) => {
          const activeTag = m.is_active ? " [Active]" : "";
          const acc = m.val_accuracy !== null ? ` · ${m.val_accuracy}%` : "";
          return `<option value="${m.id}" ${m.is_active ? "selected" : ""}>${window.UI.escapeHtml(m.name)} (${window.UI.escapeHtml(m.architecture)}${acc})${activeTag}</option>`;
        })
        .join("");
      document.getElementById("btnClassify").disabled = !selectedFile;
    } catch (err) {
      window.UI.showToast(err.message, "error");
    }
  }

  function setFile(file) {
    if (!file) return;
    selectedFile = file;
    const preview = document.getElementById("classifyPreview");
    const img = document.getElementById("classifyPreviewImg");
    const reader = new FileReader();
    reader.onload = (e) => {
      img.src = e.target.result;
      preview.style.display = "grid";
    };
    reader.readAsDataURL(file);

    const hasModel = Boolean(document.getElementById("classifyModelSelect").value);
    document.getElementById("btnClassify").disabled = !hasModel;
    document.getElementById("classifyResult").innerHTML =
      `<div class="empty-state">Ready. Click Classify Image to run inference.</div>`;
    document.getElementById("classifyTiming").textContent = "";
  }

  function clear() {
    selectedFile = null;
    document.getElementById("classifyFileInput").value = "";
    document.getElementById("classifyPreview").style.display = "none";
    document.getElementById("classifyPreviewImg").src = "";
    document.getElementById("btnClassify").disabled = true;
    document.getElementById("classifyTiming").textContent = "";
    document.getElementById("classifyResult").innerHTML =
      `<div class="empty-state">Upload an image and click Classify Image to see predictions.</div>`;
  }

  function renderResult(res) {
    document.getElementById("classifyTiming").textContent = `${res.processing_time_ms} ms · ${res.device}`;
    const topRows = (res.top_predictions || [])
      .map(
        (p) => `
          <div class="pred-row">
            <div class="pred-row-head">
              <strong>${window.UI.escapeHtml(p.class_name)}</strong>
              <span class="muted">${p.confidence.toFixed(2)}%</span>
            </div>
            <div class="pred-bar-track">
              <div class="pred-bar-fill" style="width:${Math.min(100, Math.max(0, p.confidence))}%;"></div>
            </div>
          </div>`
      )
      .join("");

    document.getElementById("classifyResult").innerHTML = `
      <div class="prediction-primary">
        <div class="muted" style="font-size:12px;">Predicted Class</div>
        <div class="prediction-class">${window.UI.escapeHtml(res.predicted_class)}</div>
        <div class="badge badge-accent">${res.confidence.toFixed(2)}% confidence</div>
      </div>
      <div style="font-size:12px;font-weight:600;color:#4b5563;margin-bottom:10px;">Top Predictions</div>
      ${topRows}
      <div class="kv-list" style="margin-top:16px;border-top:1px solid #e5e7eb;padding-top:8px;">
        <div class="kv-row"><span class="kv-key">Model</span><span class="kv-val">${window.UI.escapeHtml(res.model_name || "—")}</span></div>
        <div class="kv-row"><span class="kv-key">Architecture</span><span class="kv-val">${window.UI.escapeHtml(res.architecture || "—")}</span></div>
        <div class="kv-row"><span class="kv-key">Input Size</span><span class="kv-val">${res.image_size}x${res.image_size}px</span></div>
      </div>
    `;
  }

  function init() {
    const dropzone = document.getElementById("classifyDropzone");
    const fileInput = document.getElementById("classifyFileInput");

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) setFile(fileInput.files[0]);
    });

    document.getElementById("btnClearClassify").addEventListener("click", clear);

    document.getElementById("btnClassify").addEventListener("click", async () => {
      const modelId = document.getElementById("classifyModelSelect").value;
      if (!selectedFile) {
        window.UI.showToast("Please select an image first.", "error");
        return;
      }
      if (!modelId) {
        window.UI.showToast("No trained model available. Train a model first.", "error");
        return;
      }
      const btn = document.getElementById("btnClassify");
      btn.disabled = true;
      btn.textContent = "Classifying...";
      try {
        const form = new FormData();
        form.append("file", selectedFile);
        form.append("model_id", modelId);
        const res = await window.API.post("/api/classification/predict", form);
        renderResult(res);
      } catch (err) {
        document.getElementById("classifyResult").innerHTML =
          `<div class="empty-state" style="color:#b91c1c;">${window.UI.escapeHtml(err.message)}</div>`;
        window.UI.showToast(err.message, "error");
      } finally {
        btn.disabled = false;
        btn.innerHTML = `<i data-lucide="sparkles"></i>Classify Image`;
        window.UI.refreshIcons();
      }
    });
  }

  window.ClassificationView = { init, load };
})();
