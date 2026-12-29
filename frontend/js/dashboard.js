/* Dashboard view controller */
(function () {
  function setServerIndicator(online, isTraining) {
    const dot = document.getElementById("sidebarServerDot");
    const txt = document.getElementById("sidebarServerText");
    const badge = document.getElementById("dashServerBadge");
    if (!online) {
      dot.className = "status-dot offline";
      txt.textContent = "Offline";
      badge.className = "badge badge-danger";
      badge.textContent = "Offline";
      return;
    }
    if (isTraining) {
      dot.className = "status-dot busy";
      txt.textContent = "Training";
      badge.className = "badge badge-accent";
      badge.textContent = "Training Active";
    } else {
      dot.className = "status-dot online";
      txt.textContent = "Server Online";
      badge.className = "badge badge-success";
      badge.textContent = "Online";
    }
  }

  async function load() {
    try {
      const data = await window.API.get("/api/dashboard");
      const sys = data.system || {};
      const isTraining = Boolean(data.training_status && data.training_status.is_running);

      setServerIndicator(true, isTraining);

      document.getElementById("statDatasets").textContent = data.total_datasets ?? 0;
      document.getElementById("statModels").textContent = data.total_models ?? 0;
      document.getElementById("statSessions").textContent = data.total_training_sessions ?? 0;

      if (data.last_model) {
        document.getElementById("statLastModel").textContent = data.last_model.name;
        const acc = data.last_model.val_accuracy !== null ? `${data.last_model.val_accuracy}% val acc` : "—";
        document.getElementById("statLastModelMeta").textContent = `${data.last_model.architecture} · ${acc}`;
      } else {
        document.getElementById("statLastModel").textContent = "—";
        document.getElementById("statLastModelMeta").textContent = "No model trained yet";
      }

      document.getElementById("topbarDeviceBadge").textContent = `Device: ${(sys.device_type || "cpu").toUpperCase()}`;
      document.getElementById("topbarActiveModelBadge").textContent = data.active_model
        ? `Active: ${data.active_model.name}`
        : "No active model";

      const kvRows = [
        ["Python", sys.python_version || "—"],
        ["PyTorch", sys.pytorch_available ? sys.pytorch_version : "Not installed"],
        ["Device", sys.cuda_available ? `CUDA (${sys.device_name})` : `CPU (${sys.cpu_count} cores)`],
      ];
      if (sys.cuda_available && sys.gpu_memory_total_gb !== null) {
        kvRows.push(["GPU VRAM", `${sys.gpu_memory_total_gb} GB`]);
      }
      if (sys.cpu_percent !== null) {
        kvRows.push(["CPU Usage", `${sys.cpu_percent}%`]);
      }
      if (sys.ram_total_gb !== null) {
        kvRows.push(["RAM Usage", `${sys.ram_used_gb} / ${sys.ram_total_gb} GB (${sys.ram_percent}%)`]);
      }
      kvRows.push(["OS Platform", sys.platform || "—"]);

      document.getElementById("systemInfoList").innerHTML = kvRows
        .map(
          ([k, v]) =>
            `<div class="kv-row"><span class="kv-key">${window.UI.escapeHtml(k)}</span><span class="kv-val">${window.UI.escapeHtml(v)}</span></div>`
        )
        .join("");

      const activity = data.recent_activity || [];
      const activityEl = document.getElementById("recentActivityList");
      if (!activity.length) {
        activityEl.innerHTML = `<div class="empty-state">No activity recorded yet.</div>`;
      } else {
        activityEl.innerHTML = activity
          .map(
            (item) => `
              <div class="activity-item">
                <span>${window.UI.escapeHtml(item.message)}</span>
                <span class="activity-time">${window.UI.formatDate(item.created_at)}</span>
              </div>`
          )
          .join("");
      }
    } catch (err) {
      setServerIndicator(false, false);
      window.UI.showToast(err.message, "error");
    }
  }

  function init() {
    document.getElementById("btnRefreshDashboard").addEventListener("click", load);
  }

  window.DashboardView = { init, load };
})();
