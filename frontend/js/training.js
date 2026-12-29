/* Real-time training controller with WebSocket updates and HTML5 Canvas charts */
(function () {
  let ws = null;
  let historyPoints = [];
  let isRunning = false;

  function setStatusBadge(status) {
    const badge = document.getElementById("trainStatusBadge");
    badge.textContent = status.charAt(0).toUpperCase() + status.slice(1);
    badge.className = "badge";
    if (status === "running" || status === "preparing") badge.classList.add("badge-accent");
    if (status === "completed") badge.classList.add("badge-success");
    if (status === "failed") badge.classList.add("badge-danger");
    if (status === "stopping" || status === "stopped") badge.classList.add("badge-warning");
  }

  function updateControls(running) {
    isRunning = Boolean(running);
    document.getElementById("btnStartTraining").disabled = isRunning;
    document.getElementById("btnStopTraining").disabled = !isRunning;
  }

  function drawChart(canvasId, seriesA, seriesB, colorA, colorB, fixedMax) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const padL = 38;
    const padR = 12;
    const padT = 12;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.clearRect(0, 0, w, h);

    // Axes grid
    const allVals = [...seriesA, ...seriesB].filter((v) => typeof v === "number" && !Number.isNaN(v));
    let minVal = 0;
    let maxVal = fixedMax !== undefined ? fixedMax : Math.max(1, ...allVals) * 1.1;
    if (maxVal <= minVal) maxVal = minVal + 1;

    ctx.strokeStyle = "#e5e7eb";
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
    ctx.fillStyle = "#6b7280";

    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const y = padT + (plotH * i) / steps;
      const val = maxVal - ((maxVal - minVal) * i) / steps;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(fixedMax === 100 ? `${Math.round(val)}` : val.toFixed(2), 4, y + 4);
    }

    if (seriesA.length === 0 && seriesB.length === 0) {
      ctx.fillStyle = "#9ca3af";
      ctx.font = "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Waiting for epoch metrics...", padL + plotW / 2, padT + plotH / 2);
      ctx.textAlign = "left";
      return;
    }

    const drawLine = (values, color) => {
      if (!values.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      values.forEach((v, idx) => {
        const x = values.length === 1 ? padL + plotW / 2 : padL + (plotW * idx) / (values.length - 1);
        const norm = (v - minVal) / (maxVal - minVal);
        const y = padT + plotH - norm * plotH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    drawLine(seriesA, colorA);
    drawLine(seriesB, colorB);
  }

  function renderCharts() {
    drawChart(
      "lossChart",
      historyPoints.map((p) => p.train_loss),
      historyPoints.map((p) => p.val_loss),
      "#6d5bd0",
      "#111827"
    );
    drawChart(
      "accChart",
      historyPoints.map((p) => p.train_accuracy),
      historyPoints.map((p) => p.val_accuracy),
      "#6d5bd0",
      "#15803d",
      100
    );
  }

  function applyState(state) {
    setStatusBadge(state.status || "idle");
    updateControls(state.is_running);

    document.getElementById("trainProgressBar").style.width = `${state.progress_percent || 0}%`;
    document.getElementById("trainStatusMessage").textContent = state.message || "Ready to train.";
    document.getElementById("trainElapsed").textContent = window.UI.formatDuration(state.elapsed_seconds || 0);
    document.getElementById("metricEpoch").textContent = `${state.current_epoch || 0} / ${state.total_epochs || 0}`;
    document.getElementById("metricTrainLoss").textContent =
      state.train_loss !== null && state.train_loss !== undefined ? Number(state.train_loss).toFixed(4) : "—";
    document.getElementById("metricValLoss").textContent =
      state.val_loss !== null && state.val_loss !== undefined ? Number(state.val_loss).toFixed(4) : "—";
    document.getElementById("metricValAcc").textContent =
      state.val_accuracy !== null && state.val_accuracy !== undefined ? `${Number(state.val_accuracy).toFixed(2)}%` : "—";

    if (Array.isArray(state.history)) {
      historyPoints = state.history;
    }
    renderCharts();
  }

  function handleWsEvent(ev) {
    if (ev.type === "snapshot") {
      applyState(ev);
      return;
    }
    if (ev.type === "status") {
      setStatusBadge(ev.status || "running");
      if (ev.message) document.getElementById("trainStatusMessage").textContent = ev.message;
      return;
    }
    if (ev.type === "epoch") {
      historyPoints.push({
        epoch: ev.epoch,
        train_loss: ev.train_loss,
        val_loss: ev.val_loss,
        train_accuracy: ev.train_accuracy,
        val_accuracy: ev.val_accuracy,
      });
      setStatusBadge("running");
      updateControls(true);
      document.getElementById("trainProgressBar").style.width = `${ev.progress_percent || 0}%`;
      document.getElementById("metricEpoch").textContent = `${ev.epoch} / ${ev.total_epochs}`;
      document.getElementById("metricTrainLoss").textContent = Number(ev.train_loss).toFixed(4);
      document.getElementById("metricValLoss").textContent = Number(ev.val_loss).toFixed(4);
      document.getElementById("metricValAcc").textContent = `${Number(ev.val_accuracy).toFixed(2)}%`;
      document.getElementById("trainElapsed").textContent = window.UI.formatDuration(ev.elapsed_seconds);
      document.getElementById("trainStatusMessage").textContent =
        `Epoch ${ev.epoch}/${ev.total_epochs} · Best val acc: ${ev.best_val_accuracy}%`;
      renderCharts();
      return;
    }
    if (ev.type === "completed") {
      applyState(ev);
      if (ev.status === "completed") {
        window.UI.showToast("Training completed and model saved.", "success");
      } else {
        window.UI.showToast("Training stopped safely.", "info");
      }
      return;
    }
    if (ev.type === "error") {
      applyState(ev);
      window.UI.showToast(ev.error || "Training failed.", "error");
    }
  }

  function ensureWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    ws = window.API.connectTrainingWS(handleWsEvent, () => {
      ws = null;
    });
  }

  async function loadDatasetsDropdown() {
    const select = document.getElementById("trainDataset");
    try {
      const data = await window.API.get("/api/datasets");
      const list = data.datasets || [];
      if (!list.length) {
        select.innerHTML = `<option value="">No datasets available</option>`;
        return;
      }
      const prev = select.value;
      select.innerHTML = list
        .map(
          (d) =>
            `<option value="${d.id}">${window.UI.escapeHtml(d.name)} (${d.class_count} classes, ${d.total_images} images)</option>`
        )
        .join("");
      if (prev && list.some((d) => String(d.id) === prev)) {
        select.value = prev;
      }
    } catch (err) {
      window.UI.showToast(err.message, "error");
    }
  }

  async function load() {
    await loadDatasetsDropdown();
    try {
      const st = await window.API.get("/api/training/status");
      applyState(st);
    } catch {
      renderCharts();
    }
    ensureWebSocket();
  }

  function init() {
    document.getElementById("trainArchitecture").addEventListener("change", (ev) => {
      const sizeSelect = document.getElementById("trainImageSize");
      const pretrainedBox = document.getElementById("trainPretrained");
      if (ev.target.value === "custom_cnn") {
        sizeSelect.value = "128";
        pretrainedBox.checked = false;
        pretrainedBox.disabled = true;
      } else {
        sizeSelect.value = "224";
        pretrainedBox.disabled = false;
        pretrainedBox.checked = true;
      }
    });

    document.getElementById("trainingForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const datasetId = Number(document.getElementById("trainDataset").value);
      if (!datasetId) {
        window.UI.showToast("Please create and select a dataset first.", "error");
        return;
      }
      historyPoints = [];
      renderCharts();

      const payload = {
        dataset_id: datasetId,
        model_name: document.getElementById("trainModelName").value.trim(),
        architecture: document.getElementById("trainArchitecture").value,
        epochs: Number(document.getElementById("trainEpochs").value),
        batch_size: Number(document.getElementById("trainBatchSize").value),
        learning_rate: Number(document.getElementById("trainLR").value),
        train_split: Number(document.getElementById("trainSplit").value),
        image_size: Number(document.getElementById("trainImageSize").value),
        optimizer: document.getElementById("trainOptimizer").value,
        early_stopping: document.getElementById("trainEarlyStopping").checked,
        early_stopping_patience: 4,
        use_pretrained: document.getElementById("trainPretrained").checked,
      };

      try {
        const res = await window.API.post("/api/training/start", payload);
        applyState(res);
        ensureWebSocket();
        window.UI.showToast("Training started.", "success");
      } catch (err) {
        window.UI.showToast(err.message, "error");
      }
    });

    document.getElementById("btnStopTraining").addEventListener("click", async () => {
      try {
        const res = await window.API.post("/api/training/stop", {});
        window.UI.showToast(res.message || "Stop requested.", "info");
      } catch (err) {
        window.UI.showToast(err.message, "error");
      }
    });
  }

  window.TrainingView = { init, load };
})();
