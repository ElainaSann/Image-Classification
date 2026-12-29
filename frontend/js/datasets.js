/* Dataset management view controller */
(function () {
  let datasets = [];
  let selectedDatasetId = null;
  let selectedClassName = null;

  async function load() {
    try {
      const data = await window.API.get("/api/datasets");
      datasets = data.datasets || [];
      if (selectedDatasetId && !datasets.some((d) => d.id === selectedDatasetId)) {
        selectedDatasetId = null;
        selectedClassName = null;
      }
      if (!selectedDatasetId && datasets.length) {
        selectedDatasetId = datasets[0].id;
      }
      renderDatasetList();
      await renderDatasetDetail();
    } catch (err) {
      window.UI.showToast(err.message, "error");
    }
  }

  function renderDatasetList() {
    const list = document.getElementById("datasetList");
    if (!datasets.length) {
      list.innerHTML = `<div class="empty-state">No datasets yet. Create one above.</div>`;
      return;
    }
    list.innerHTML = datasets
      .map(
        (d) => `
          <button class="list-item ${d.id === selectedDatasetId ? "active" : ""}" data-id="${d.id}">
            <div>
              <div style="font-weight:500;">${window.UI.escapeHtml(d.name)}</div>
              <div class="muted" style="font-size:12px;">${d.class_count} classes · ${d.total_images} images</div>
            </div>
          </button>`
      )
      .join("");

    list.querySelectorAll(".list-item").forEach((btn) => {
      btn.addEventListener("click", async () => {
        selectedDatasetId = Number(btn.dataset.id);
        selectedClassName = null;
        renderDatasetList();
        await renderDatasetDetail();
      });
    });
  }

  async function renderDatasetDetail() {
    const panel = document.getElementById("datasetDetailPanel");
    if (!selectedDatasetId) {
      panel.innerHTML = `<div class="empty-state">Select or create a dataset to manage classes and upload images.</div>`;
      return;
    }

    try {
      const ds = await window.API.get(`/api/datasets/${selectedDatasetId}`);
      const classes = ds.classes || [];
      if (selectedClassName && !classes.some((c) => c.name === selectedClassName)) {
        selectedClassName = null;
      }
      if (!selectedClassName && classes.length) {
        selectedClassName = classes[0].name;
      }

      const classTabs = classes
        .map(
          (c) => `
            <button class="class-tab ${c.name === selectedClassName ? "active" : ""}" data-class="${window.UI.escapeHtml(c.name)}">
              <span>${window.UI.escapeHtml(c.name)}</span>
              <span class="badge">${c.image_count}</span>
            </button>`
        )
        .join("");

      panel.innerHTML = `
        <div class="panel-header">
          <div>
            <h3 class="panel-title">${window.UI.escapeHtml(ds.name)}</h3>
            <div class="muted" style="font-size:12px;">${ds.class_count} classes · ${ds.total_images} total images · path: datasets/${window.UI.escapeHtml(ds.slug)}/</div>
          </div>
          <button class="btn btn-danger btn-sm" id="btnDeleteDataset">Delete Dataset</button>
        </div>

        <form id="createClassForm" class="inline-actions" style="margin-bottom:16px;">
          <input class="input" id="newClassName" placeholder="Add class (e.g. cat)" style="max-width:240px;" required />
          <button class="btn btn-primary btn-sm" type="submit">Add Class</button>
        </form>

        <div class="class-tabs">${classTabs || `<span class="muted">No classes yet. Add at least 2 classes to train.</span>`}</div>
        <div id="classImagesArea"></div>
      `;

      document.getElementById("btnDeleteDataset").addEventListener("click", async () => {
        if (!confirm(`Delete dataset "${ds.name}" and all its images?`)) return;
        try {
          await window.API.del(`/api/datasets/${ds.id}`);
          window.UI.showToast(`Deleted dataset "${ds.name}".`, "success");
          selectedDatasetId = null;
          selectedClassName = null;
          await load();
        } catch (err) {
          window.UI.showToast(err.message, "error");
        }
      });

      document.getElementById("createClassForm").addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const input = document.getElementById("newClassName");
        const name = input.value.trim();
        if (!name) return;
        try {
          const res = await window.API.post(`/api/datasets/${ds.id}/classes`, { name });
          selectedClassName = res.class_name;
          input.value = "";
          window.UI.showToast(`Added class "${res.class_name}".`, "success");
          await load();
        } catch (err) {
          window.UI.showToast(err.message, "error");
        }
      });

      panel.querySelectorAll(".class-tab").forEach((tab) => {
        tab.addEventListener("click", async () => {
          selectedClassName = tab.dataset.class;
          panel.querySelectorAll(".class-tab").forEach((t) => t.classList.toggle("active", t === tab));
          await renderClassImages(ds.id, selectedClassName);
        });
      });

      if (selectedClassName) {
        await renderClassImages(ds.id, selectedClassName);
      }
    } catch (err) {
      panel.innerHTML = `<div class="empty-state">${window.UI.escapeHtml(err.message)}</div>`;
    }
  }

  async function renderClassImages(datasetId, className) {
    const area = document.getElementById("classImagesArea");
    if (!area) return;

    try {
      const data = await window.API.get(`/api/datasets/${datasetId}/classes/${encodeURIComponent(className)}/images`);
      const images = data.images || [];

      const tiles = images
        .map(
          (img) => `
            <div class="image-tile">
              <img src="${window.UI.escapeHtml(img.thumbnail_url)}" alt="${window.UI.escapeHtml(img.filename)}" loading="lazy" />
              <button class="image-tile-delete" title="Delete image" data-file="${window.UI.escapeHtml(img.filename)}">
                <i data-lucide="x"></i>
              </button>
            </div>`
        )
        .join("");

      area.innerHTML = `
        <div class="inline-actions" style="justify-content:space-between;margin-bottom:12px;">
          <span style="font-weight:500;">Class: ${window.UI.escapeHtml(className)} (${images.length} images)</span>
          <button class="btn btn-danger btn-sm" id="btnDeleteClass">Delete Class</button>
        </div>

        <div class="dropzone" id="datasetDropzone">
          <div class="dropzone-text">Drop images here or click to upload to "${window.UI.escapeHtml(className)}"</div>
          <div class="dropzone-hint">Multiple JPG, JPEG, PNG, or WEBP files supported</div>
          <input type="file" id="datasetFileInput" accept=".jpg,.jpeg,.png,.webp" multiple hidden />
        </div>

        <div class="image-grid">${tiles || `<div class="empty-state" style="grid-column:1/-1;">No images in this class yet.</div>`}</div>
      `;

      window.UI.refreshIcons();

      document.getElementById("btnDeleteClass").addEventListener("click", async () => {
        if (!confirm(`Delete class "${className}" and all its images?`)) return;
        try {
          await window.API.del(`/api/datasets/${datasetId}/classes/${encodeURIComponent(className)}`);
          selectedClassName = null;
          window.UI.showToast(`Deleted class "${className}".`, "success");
          await load();
        } catch (err) {
          window.UI.showToast(err.message, "error");
        }
      });

      const dropzone = document.getElementById("datasetDropzone");
      const fileInput = document.getElementById("datasetFileInput");
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files.length) {
          uploadFiles(datasetId, className, e.dataTransfer.files);
        }
      });
      fileInput.addEventListener("change", () => {
        if (fileInput.files.length) uploadFiles(datasetId, className, fileInput.files);
      });

      area.querySelectorAll(".image-tile-delete").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const fname = btn.dataset.file;
          try {
            await window.API.del(
              `/api/datasets/${datasetId}/classes/${encodeURIComponent(className)}/images/${encodeURIComponent(fname)}`
            );
            await load();
          } catch (err) {
            window.UI.showToast(err.message, "error");
          }
        });
      });
    } catch (err) {
      area.innerHTML = `<div class="empty-state">${window.UI.escapeHtml(err.message)}</div>`;
    }
  }

  async function uploadFiles(datasetId, className, fileList) {
    const form = new FormData();
    Array.from(fileList).forEach((f) => form.append("files", f));
    try {
      const res = await window.API.post(
        `/api/datasets/${datasetId}/classes/${encodeURIComponent(className)}/images`,
        form
      );
      if (res.uploaded_count > 0) {
        window.UI.showToast(`Uploaded ${res.uploaded_count} image(s) to "${className}".`, "success");
      }
      if (res.rejected && res.rejected.length) {
        window.UI.showToast(`${res.rejected.length} file(s) rejected: ${res.rejected[0].reason}`, "error");
      }
      await load();
    } catch (err) {
      window.UI.showToast(err.message, "error");
    }
  }

  function init() {
    document.getElementById("createDatasetForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const input = document.getElementById("newDatasetName");
      const name = input.value.trim();
      if (!name) return;
      try {
        const created = await window.API.post("/api/datasets", { name });
        input.value = "";
        selectedDatasetId = created.id;
        selectedClassName = null;
        window.UI.showToast(`Created dataset "${created.name}".`, "success");
        await load();
      } catch (err) {
        window.UI.showToast(err.message, "error");
      }
    });
  }

  window.DatasetsView = { init, load };
})();
