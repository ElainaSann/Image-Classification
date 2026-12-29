/* Model management view controller */
(function () {
  async function load() {
    const wrap = document.getElementById("modelsTableWrap");
    try {
      const data = await window.API.get("/api/models");
      const models = data.models || [];
      if (!models.length) {
        wrap.innerHTML = `<div class="empty-state">No trained models yet. Train a model on the Training page.</div>`;
        return;
      }

      const rows = models
        .map((m) => {
          const statusBadge = m.is_active
            ? `<span class="badge badge-success">Active</span>`
            : `<span class="badge">Saved</span>`;
          const acc = m.val_accuracy !== null ? `${Number(m.val_accuracy).toFixed(2)}%` : "—";
          return `
            <tr>
              <td>
                <strong>${window.UI.escapeHtml(m.name)}</strong>
                <div class="muted" style="font-size:11px;">${window.UI.escapeHtml(m.class_names.join(", "))}</div>
              </td>
              <td><span class="badge">${window.UI.escapeHtml(m.architecture)}</span></td>
              <td>${window.UI.escapeHtml(m.dataset_name)}</td>
              <td>${m.num_classes}</td>
              <td>${acc}</td>
              <td>${window.UI.formatBytes(m.file_size_bytes)}</td>
              <td>${statusBadge}</td>
              <td class="muted">${window.UI.formatDate(m.created_at)}</td>
              <td>
                <div class="inline-actions">
                  ${
                    m.is_active
                      ? ""
                      : `<button class="btn btn-sm" data-activate="${m.id}">Activate</button>`
                  }
                  <button class="btn btn-danger btn-sm" data-delete="${m.id}" data-name="${window.UI.escapeHtml(m.name)}">Delete</button>
                </div>
              </td>
            </tr>`;
        })
        .join("");

      wrap.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Architecture</th>
              <th>Dataset</th>
              <th>Classes</th>
              <th>Val Accuracy</th>
              <th>Size</th>
              <th>Status</th>
              <th>Trained</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>`;

      wrap.querySelectorAll("[data-activate]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await window.API.post(`/api/models/${btn.dataset.activate}/activate`, {});
            window.UI.showToast("Model activated for classification.", "success");
            await load();
            window.DashboardView.load();
          } catch (err) {
            window.UI.showToast(err.message, "error");
          }
        });
      });

      wrap.querySelectorAll("[data-delete]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const name = btn.dataset.name;
          if (!confirm(`Delete model "${name}" permanently?`)) return;
          try {
            await window.API.del(`/api/models/${btn.dataset.delete}`);
            window.UI.showToast(`Deleted model "${name}".`, "success");
            await load();
            window.DashboardView.load();
          } catch (err) {
            window.UI.showToast(err.message, "error");
          }
        });
      });
    } catch (err) {
      wrap.innerHTML = `<div class="empty-state">${window.UI.escapeHtml(err.message)}</div>`;
    }
  }

  function init() {
    document.getElementById("btnRefreshModels").addEventListener("click", load);
  }

  window.ModelsView = { init, load };
})();
