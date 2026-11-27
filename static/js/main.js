(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);

  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }
  function ul(items) {
    if (!items || !items.length) return "";
    return "<ul>" + items.map((i) => "<li>" + esc(i) + "</li>").join("") + "</ul>";
  }
  function meter(pct, cls) {
    const p = Math.max(0, Math.min(100, Number(pct) || 0));
    return '<div class="meter ' + (cls || "") + '" role="img" aria-label="' + p.toFixed(1) +
      ' percent"><span style="width:' + p + '%"></span></div>';
  }
  function alertBox(kind, html) {
    return '<div class="alert alert-' + kind + '" role="alert">' + html + "</div>";
  }

  // ---------------------------------------------------------------- navigation
  const toggle = $("#nav-toggle");
  const nav = $("#site-nav");
  if (toggle && nav) {
    toggle.addEventListener("click", () => {
      const open = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // ---------------------------------------------------------------- network
  async function send(url, options) {
    let res;
    try {
      res = await fetch(url, options);
    } catch (err) {
      return { ok: false, error: "Could not reach the server. Is the application still running?", code: "network" };
    }
    let data = null;
    try { data = await res.json(); } catch (err) { /* not JSON */ }
    if (!data) data = { ok: false, error: "Unexpected response from the server (HTTP " + res.status + ").", code: "bad_response" };
    data._status = res.status;
    return data;
  }

  function showError(container, data) {
    const kind = data.code === "model_unavailable" ? "info" : "error";
    const title = data.code === "model_unavailable" ? "Model not available" : "Could not complete the analysis";
    container.innerHTML = alertBox(kind, "<strong>" + esc(title) + "</strong><p class=\"preline\">" + esc(data.error) + "</p>");
  }

  // ---------------------------------------------------------------- renderers
  function renderDetection(d) {
    const info = d.info || {};
    let html = '<div class="card"><div class="result-head"><div>' +
      '<p class="muted small">Predicted class (image classification)</p>' +
      '<div class="big">' + esc(d.crop) + " · " + esc(d.disease) + "</div>" +
      (d.is_healthy ? '<span class="badge badge-ok">Looks healthy</span>' : "") +
      "</div><div style=\"min-width:200px\"><p class=\"muted small\">Model confidence</p>" +
      '<div class="big">' + Number(d.confidence).toFixed(1) + "%</div>" + meter(d.confidence) + "</div></div>";
    if (d.low_confidence) {
      html += alertBox("warn", "<strong>Low confidence.</strong> The top class is below " +
        Number(d.low_confidence_threshold).toFixed(0) + "% (a display threshold, not a validated cut-off). " +
        "Try a clearer photo of a single leaf and treat this result with caution.");
    }
    html += '<h3>Other likely classes</h3>';
    (d.top_predictions || []).forEach((t) => {
      html += '<div class="bar-row"><span>' + esc(t.crop + " · " + t.disease) + "</span>" +
        meter(t.confidence) + "<span>" + Number(t.confidence).toFixed(1) + "%</span></div>";
    });
    html += '<p class="muted small">' + esc(d.scope_note) + "</p></div>";

    html += '<div class="card"><h2>About: ' + esc(info.name) + "</h2><p>" + esc(info.summary) + "</p>";
    if (info.conditions) html += "<p><strong>Conditions that favour it:</strong> " + esc(info.conditions) + "</p>";
    if (info.management && info.management.length) html += "<h3>Management</h3>" + ul(info.management);
    if (info.prevention && info.prevention.length) html += "<h3>Prevention</h3>" + ul(info.prevention);
    if (!info.matched) html += '<p class="muted">No detailed notes are stored for this exact class.</p>';
    html += '<p class="muted small">' + esc(info.disclaimer) + "</p></div>";
    return html;
  }

  function renderSeverity(d) {
    const mi = d.model_info || {};
    let html = '<div class="card"><div class="result-head"><div>' +
      '<p class="muted small">Measured lesion area</p><div class="big">' + Number(d.severity_percent).toFixed(1) + "%</div>" +
      '<span class="badge badge-warn">' + esc(d.category) + "</span></div>" +
      '<div style="min-width:220px"><p class="muted small">Share of leaf affected</p>' + meter(d.severity_percent, "sev") + "</div></div>" +
      "<p>" + esc(d.advice) + "</p>" +
      '<div class="two-col"><div><p class="muted small">Segmentation overlay (red = lesion, green = healthy leaf)</p>' +
      '<img alt="Segmentation overlay" src="' + esc(d.overlay) + '"></div><div>' +
      "<h3>Details</h3><ul><li>Lesion pixels: " + esc(d.lesion_pixels) + "</li><li>Leaf pixels (incl. lesion): " + esc(d.leaf_pixels) + "</li>" +
      "<li>Analysed at: " + esc(d.analysed_size[0] + " × " + d.analysed_size[1]) + " px</li>";
    if (mi.n_images) html += "<li>Model trained on " + esc(mi.n_images) + " annotated images</li>";
    if (mi.heldout_severity_mae_pp !== undefined && mi.heldout_severity_mae_pp !== null) {
      html += "<li>Held-out severity error: " + esc(mi.heldout_severity_mae_pp) + " percentage points (mean absolute, " +
        esc(mi.n_test_images) + " test images)</li>";
    }
    html += "</ul><h3>Method</h3><p>" + esc(d.method) + "</p></div></div>" +
      "<h3>Caveats</h3>" + ul(d.caveats) + "</div>";
    return html;
  }

  function renderRisk(d) {
    let html = '<div class="card"><div class="result-head"><div>';
    if (d.category !== undefined) {
      html += '<p class="muted small">Predicted ' + esc(d.target) + '</p><div class="big">' + esc(d.category) + "</div>" +
        '<p class="muted small">Model probability for this class: ' + Number(d.confidence).toFixed(1) + "%</p>";
    } else {
      html += '<p class="muted small">Predicted ' + esc(d.target) + '</p><div class="big">' + esc(d.score) + "</div>";
    }
    html += "</div></div>";
    (d.warnings || []).forEach((w) => { html += alertBox("warn", esc(w)); });
    if (d.probabilities) {
      html += "<h3>Class probabilities</h3>";
      d.probabilities.forEach((p) => {
        html += '<div class="bar-row"><span>' + esc(p["class"]) + "</span>" + meter(p.probability) +
          "<span>" + Number(p.probability).toFixed(1) + "%</span></div>";
      });
    }
    if (d.factors && d.factors.length) {
      html += "<h3>Factors the model relies on most (global importance)</h3>" +
        '<div class="table-wrap"><table><thead><tr><th>Factor</th><th>Importance</th><th>Your value</th></tr></thead><tbody>';
      d.factors.forEach((f) => {
        html += "<tr><td>" + esc(f.feature) + "</td><td>" + Number(f.importance).toFixed(1) + "%</td><td>" + esc(f.your_value) + "</td></tr>";
      });
      html += "</tbody></table></div>";
    }
    if (d.advice && d.advice.length) html += "<h3>Suggested monitoring</h3>" + ul(d.advice);
    html += "<h3>Limitations</h3>" + ul(d.limitations);
    html += '<p class="muted small">Model: ' + esc(d.algorithm) + " trained on " + esc(d.trained_on) + ".</p></div>";
    return html;
  }

  // ---------------------------------------------------------------- upload forms
  function initUpload(form) {
    const kind = form.dataset.kind;
    const endpoint = form.dataset.endpoint;
    const maxMb = Number(form.dataset.maxMb) || 8;
    const zone = $("#drop-zone");
    const input = $("#file-input");
    const preview = $("#preview");
    const previewImg = $("#preview-img");
    const previewName = $("#preview-name");
    const result = $("#result");
    const loading = $("#loading");
    const button = $("#submit-btn");
    const render = kind === "severity" ? renderSeverity : renderDetection;

    function chooseFile() { input.click(); }
    zone.addEventListener("click", chooseFile);
    zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); chooseFile(); } });
    ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("drag"); }));
    zone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        showPreview();
      }
    });
    input.addEventListener("change", showPreview);

    function showPreview() {
      result.innerHTML = "";
      const file = input.files[0];
      if (!file) { preview.hidden = true; return; }
      previewName.textContent = file.name + " (" + (file.size / 1024 / 1024).toFixed(2) + " MB)";
      const url = URL.createObjectURL(file);
      previewImg.onload = () => URL.revokeObjectURL(url);
      previewImg.src = url;
      preview.hidden = false;
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      result.innerHTML = "";
      const file = input.files[0];
      if (!file) { showError(result, { code: "client", error: "Please choose an image first." }); return; }
      if (!file.type.startsWith("image/")) { showError(result, { code: "client", error: "That file is not an image." }); return; }
      if (file.size > maxMb * 1024 * 1024) { showError(result, { code: "client", error: "The file is larger than " + maxMb + " MB." }); return; }

      const body = new FormData();
      body.append("image", file);
      button.disabled = true;
      loading.hidden = false;
      const data = await send(endpoint, { method: "POST", body: body });
      loading.hidden = true;
      button.disabled = false;
      if (data.ok) result.innerHTML = render(data); else showError(result, data);
      result.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  // ---------------------------------------------------------------- risk form
  function initRisk(form) {
    const result = $("#result");
    const loading = $("#loading");
    const button = $("#submit-btn");
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      result.innerHTML = "";
      const values = {};
      const missing = [];
      form.querySelectorAll("input, select").forEach((el) => {
        values[el.name] = el.value;
        if (String(el.value).trim() === "") missing.push(el.name.replace(/_/g, " "));
      });
      if (missing.length) {
        showError(result, { code: "client", error: "Please fill in: " + missing.join(", ") + "." });
        return;
      }
      button.disabled = true;
      loading.hidden = false;
      const data = await send(form.dataset.endpoint, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values),
      });
      loading.hidden = true;
      button.disabled = false;
      if (data.ok) result.innerHTML = renderRisk(data); else showError(result, data);
      result.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  // ---------------------------------------------------------------- dashboard
  function initDashboard() {
    const clear = $("#clear-history");
    if (!clear) return;
    clear.addEventListener("click", async () => {
      if (!window.confirm("Delete all saved results?")) return;
      const data = await send("/api/history/clear", { method: "POST" });
      if (data.ok) window.location.reload();
    });
  }

  const uploadForm = $("#upload-form");
  if (uploadForm) initUpload(uploadForm);
  const riskForm = $("#risk-form");
  if (riskForm) initRisk(riskForm);
  initDashboard();
})();
