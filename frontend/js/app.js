/* Main SPA navigation, history view, and settings controller */
(function () {
  const PAGE_TITLES = {
    dashboard: "Dashboard",
    datasets: "Datasets",
    training: "Training",
    classification: "Classification",
    models: "Models",
    history: "History",
    settings: "Settings",
  };

  async function navigate(page) {
    if (!PAGE_TITLES[page]) return;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === page);
    });
    document.querySelectorAll(".page").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${page}`);
    });
    document.getElementById("topbarTitle").textContent = PAGE_TITLES[page];
    document.getElementById("sidebar").classList.remove("open");

    if (page === "dashboard") await window.DashboardView.load();
    if (page === "datasets") await window.DatasetsView.load();
    if (page === "training") await window.TrainingView.load();
    if (page === "classification") await window.ClassificationView.load();
    if (page === "models") await window.ModelsView.load();
    if (page === "history") await loadHistory();
    if (page === "settings") await loadSettings();
    window.UI.refreshIcons();
  }

  async function loadHistory() {
    const wrap = document.getElementById("historyTableWrap");
    try {
      const data = await window.API.get("/api/training/history");
      const sessions = data.sessions || [];
      if (!sessions.length) {
        wrap.innerHTML = `<div class="empty-state">No training sessions recorded yet.</div>`;
        return;
      }
      const rows = sessions
        .map((s) => {
          const badgeClass =
            s.status === "completed"
              ? "badge-success"
              : s.status === "failed"
              ? "badge-danger"
              : s.status === "stopped"
              ? "badge-warning"
              : "badge-accent";
          return `
            <tr>
              <td><strong>${window.UI.escapeHtml(s.model_name)}</strong></td>
              <td>${window.UI.escapeHtml(s.dataset_name)}</td>
              <td><span class="badge">${window.UI.escapeHtml(s.architecture)}</span></td>
              <td>${s.completed_epochs} / ${s.epochs}</td>
              <td>${s.batch_size}</td>
              <td>${s.learning_rate}</td>
              <td>${s.final_train_loss !== null ? s.final_train_loss.toFixed(4) : "—"}</td>
              <td>${s.final_val_loss !== null ? s.final_val_loss.toFixed(4) : "—"}</td>
              <td>${s.best_val_accuracy !== null ? `${s.best_val_accuracy.toFixed(2)}%` : "—"}</td>
              <td>${window.UI.formatDuration(s.duration_seconds)}</td>
              <td><span class="badge ${badgeClass}">${window.UI.escapeHtml(s.status)}</span></td>
              <td class="muted">${window.UI.formatDate(s.started_at)}</td>
            </tr>`;
        })
        .join("");

      wrap.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Dataset</th>
              <th>Architecture</th>
              <th>Epochs</th>
              <th>Batch</th>
              <th>LR</th>
              <th>Train Loss</th>
              <th>Val Loss</th>
              <th>Best Val Acc</th>
              <th>Duration</th>
              <th>Status</th>
              <th>Started</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>`;
    } catch (err) {
      wrap.innerHTML = `<div class="empty-state">${window.UI.escapeHtml(err.message)}</div>`;
    }
  }

  async function loadSettings() {
    try {
      const s = await window.API.get("/api/settings");
      document.getElementById("settingDevice").value = s.device_preference || "auto";
      document.getElementById("settingMaxUpload").value = s.max_upload_mb ?? 15;
      document.getElementById("settingAutoActivate").checked = Boolean(s.auto_activate_best);
    } catch (err) {
      window.UI.showToast(err.message, "error");
    }
  }

  async function saveSettings(ev) {
    ev.preventDefault();
    try {
      await window.API.put("/api/settings", {
        device_preference: document.getElementById("settingDevice").value,
        max_upload_mb: Number(document.getElementById("settingMaxUpload").value),
        auto_activate_best: document.getElementById("settingAutoActivate").checked,
      });
      window.UI.showToast("Settings saved.", "success");
    } catch (err) {
      window.UI.showToast(err.message, "error");
    }
  }

  function init() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => navigate(btn.dataset.page));
    });

    document.getElementById("menuToggle").addEventListener("click", () => {
      document.getElementById("sidebar").classList.toggle("open");
    });

    document.getElementById("btnRefreshHistory").addEventListener("click", loadHistory);
    document.getElementById("settingsForm").addEventListener("submit", saveSettings);

    window.DashboardView.init();
    window.DatasetsView.init();
    window.TrainingView.init();
    window.ClassificationView.init();
    window.ModelsView.init();

    window.UI.refreshIcons();
    navigate("dashboard");
  }

  window.App = { navigate, loadHistory };
  document.addEventListener("DOMContentLoaded", init);
})();
