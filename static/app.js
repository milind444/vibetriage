"use strict";
/* VibeTriage frontend — vanilla JS, no dependencies. */

const FAULT_LABELS = {
  normal: "Normal / Healthy",
  bearing_wear: "Bearing Wear",
  misalignment: "Misalignment",
  unbalance: "Unbalance",
  cavitation: "Cavitation",
};
const FAULT_ORDER = ["normal", "bearing_wear", "misalignment", "unbalance", "cavitation"];
const FALLBACK_SCENARIOS = [
  { id: "normal", label: "Normal / Healthy", description: "Healthy machine: modest 1× component, low noise floor." },
  { id: "bearing_wear", label: "Bearing Wear", description: "Impulsive defect-frequency impacts (BPFO/BPFI) with high-frequency resonance." },
  { id: "misalignment", label: "Misalignment", description: "Strong 2× shaft-speed harmonic, often exceeding 1×." },
  { id: "unbalance", label: "Unbalance", description: "Dominant 1× shaft-speed vibration from mass imbalance." },
  { id: "cavitation", label: "Cavitation", description: "Broadband high-frequency noise from collapsing vapour bubbles (pumps)." },
];
const SEVERITY_CLASS = { Healthy: "sev-healthy", Advisory: "sev-advisory", Warning: "sev-warning", Critical: "sev-critical" };
const SEVERITY_COLOR = { Healthy: "#16a34a", Advisory: "#ca8a04", Warning: "#ea580c", Critical: "#dc2626" };

let currentResult = null;
let scenarios = FALLBACK_SCENARIOS.slice();
let currentMode = "synthetic";
let resizeTimer = null;

/* ---------- helpers ---------- */
const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}
function num(value, digits = 3) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (n !== 0 && (Math.abs(n) >= 10000 || Math.abs(n) < 0.001)) return n.toExponential(2);
  return n.toFixed(digits).replace(/\.?0+$/, "") || "0";
}
function pct(value, digits = 1) {
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(digits)}%` : "—";
}
function humanFault(id, label) {
  return label || FAULT_LABELS[id] || String(id || "Unknown").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}
function formatTime(iso) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? String(iso ?? "—") : d.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}
async function fetchJson(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    throw new Error(`Could not reach the server (${err.message}). Is the backend running?`);
  }
  let data = null;
  try { data = await response.json(); } catch (_) { /* non-JSON body */ }
  if (!response.ok) {
    let detail = data && (data.detail ?? data.message ?? data.error);
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
    if (detail && typeof detail === "object") detail = JSON.stringify(detail);
    throw new Error(detail ? String(detail) : `Request failed with status ${response.status}.`);
  }
  return data;
}
function showError(message) {
  $("error-message").textContent = message;
  $("error-banner").hidden = false;
  $("error-banner").scrollIntoView({ behavior: "smooth", block: "nearest" });
}
function hideError() { $("error-banner").hidden = true; }

/* ---------- tabs ---------- */
function switchTab(name, focusTab = false) {
  document.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    if (active && focusTab) tab.focus();
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    const active = panel.id === `panel-${name}`;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
  if (name === "deepdive" && currentResult) requestAnimationFrame(drawAllPlots);
  if (name === "log") loadHistory();
}
function initTabs() {
  const tabs = [...document.querySelectorAll(".tab")];
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
    tab.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = tabs[(i + 1) % tabs.length];
      else if (e.key === "ArrowLeft") next = tabs[(i - 1 + tabs.length) % tabs.length];
      else if (e.key === "Home") next = tabs[0];
      else if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) { e.preventDefault(); switchTab(next.dataset.tab, true); }
    });
  });
  document.querySelectorAll("[data-goto]").forEach((el) =>
    el.addEventListener("click", () => switchTab(el.dataset.goto)));
  $("goto-deepdive").addEventListener("click", () => switchTab("deepdive"));
}

/* ---------- health + scenarios ---------- */
async function loadHealth() {
  const pill = $("health-pill");
  try {
    const data = await fetchJson("/api/health");
    pill.className = "health-pill is-ok";
    $("health-text").textContent = data.model_ready ? "Service OK · model ready" : "Service OK · model loading";
    if (data.version) {
      $("version-text").textContent = `v${data.version}`;
      $("footer-version").textContent = data.version;
    }
  } catch (_) {
    pill.className = "health-pill is-down";
    $("health-text").textContent = "Service unreachable";
  }
}
function renderScenarios() {
  const select = $("scenario");
  const previous = select.value;
  select.innerHTML = scenarios.map((s) =>
    `<option value="${escapeHtml(s.id)}">${escapeHtml(s.label || humanFault(s.id))}</option>`).join("");
  if (scenarios.some((s) => s.id === previous)) select.value = previous;
  updateScenarioDesc();
}
function updateScenarioDesc() {
  const found = scenarios.find((s) => s.id === $("scenario").value);
  $("scenario-desc").textContent = found?.description || "";
}
async function loadScenarios() {
  renderScenarios(); // fallback first so the form is usable immediately
  try {
    const data = await fetchJson("/api/scenarios");
    if (Array.isArray(data.scenarios) && data.scenarios.length) {
      scenarios = data.scenarios;
      renderScenarios();
    }
  } catch (_) { /* keep hardcoded fallback */ }
}

/* ---------- mode toggle + form ---------- */
function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-checked", String(active));
  });
  $("synthetic-fields").hidden = mode !== "synthetic";
  $("upload-fields").hidden = mode !== "upload";
}
function setRunning(running) {
  $("run-btn").disabled = running;
  $("run-spinner").hidden = !running;
  $("run-label").textContent = running ? "Analysing signal…" : "Run Triage";
}
async function runTriage(event) {
  event.preventDefault();
  hideError();
  const machineId = $("machine-id").value.trim();
  const machineType = $("machine-type").value;
  const rpm = Number($("rpm").value);
  if (!machineId) return showError("Please enter a Machine ID.");
  if (!Number.isFinite(rpm) || rpm <= 0) return showError("Please enter a valid shaft speed (RPM greater than 0).");

  setRunning(true);
  try {
    let result;
    if (currentMode === "synthetic") {
      result = await fetchJson("/api/triage/synthetic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario: $("scenario").value,
          machine_id: machineId,
          machine_type: machineType,
          rpm,
          severity: Number($("severity").value) / 100,
          duration: Number($("duration").value),
          sample_rate: Number($("sample-rate").value),
          seed: Number($("seed").value) || 0,
        }),
      });
    } else {
      const file = $("file-input").files[0];
      if (!file) throw new Error("Please choose a .wav or .csv file to upload.");
      if (!/\.(wav|csv)$/i.test(file.name)) throw new Error("Only .wav and .csv files are supported.");
      const form = new FormData();
      form.append("file", file);
      form.append("machine_id", machineId);
      form.append("machine_type", machineType);
      form.append("rpm", String(rpm));
      form.append("sample_rate", String(Number($("csv-sample-rate").value) || 8000));
      result = await fetchJson("/api/triage/upload", { method: "POST", body: form });
    }
    renderResult(result);
    loadHistory();
  } catch (err) {
    showError(err.message || "Triage failed.");
  } finally {
    setRunning(false);
  }
}

/* ---------- render result ---------- */
function metricCard(label, value, unit = "") {
  return `<div class="metric"><div class="m-label">${escapeHtml(label)}</div>
    <div class="m-value">${escapeHtml(value)}${unit ? ` <span class="m-unit">${escapeHtml(unit)}</span>` : ""}</div></div>`;
}
function checklistItems(items) {
  if (!Array.isArray(items) || !items.length) return `<li class="none">Nothing required.</li>`;
  return items.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
}

function renderResult(result) {
  currentResult = result;
  const d = result.diagnosis || {};
  const f = result.features || {};
  const severity = d.severity || "Advisory";
  const health = Math.max(0, Math.min(100, Number(d.health_score) || 0));

  $("empty-state").hidden = true;
  $("results").hidden = false;

  // Gauge
  const circumference = 2 * Math.PI * 58;
  const arc = $("gauge-arc");
  arc.style.stroke = SEVERITY_COLOR[severity] || "#0f766e";
  arc.style.strokeDasharray = String(circumference);
  arc.style.strokeDashoffset = String(circumference * (1 - health / 100));
  $("gauge-value").textContent = String(Math.round(health));
  $("gauge").setAttribute("aria-label", `Health score ${Math.round(health)} out of 100, severity ${severity}`);

  const sourceLabel = result.source === "upload"
    ? `Upload${result.filename ? ` · ${result.filename}` : ""}`
    : `Synthetic · ${humanFault(result.scenario)}`;
  $("result-meta").textContent =
    `${result.machine_id ?? ""} · ${result.machine_type ?? ""} · ${sourceLabel} · ${formatTime(result.created_at)}`;
  $("top-fault-label").textContent = humanFault(d.top_fault, d.top_label);
  const badge = $("severity-badge");
  badge.textContent = severity;
  badge.className = `badge ${SEVERITY_CLASS[severity] || "sev-advisory"}`;
  $("confidence-value").textContent = pct(d.confidence);
  $("anomaly-value").textContent = pct(d.anomaly_score);
  $("result-context").textContent =
    `${num(result.rpm, 0)} RPM · ${num(result.sample_rate, 0)} Hz sample rate · ${num(result.duration_s, 2)} s analysed` +
    (result.id != null ? ` · Record #${result.id}` : "");
  if (result.id != null) {
    $("pdf-link").href = `/api/report/${encodeURIComponent(result.id)}.pdf`;
    $("pdf-link").removeAttribute("aria-disabled");
  }

  // Probability bars (all five classes, fixed order)
  const probs = d.probabilities || {};
  $("prob-bars").innerHTML = FAULT_ORDER.map((key) => {
    const p = Math.max(0, Math.min(1, Number(probs[key]) || 0));
    const isTop = key === d.top_fault;
    return `<div class="prob-row${isTop ? " is-top" : ""}${isTop && key !== "normal" ? " is-fault" : ""}">
      <span class="prob-label">${escapeHtml(FAULT_LABELS[key])}</span>
      <span class="prob-track" role="img" aria-label="${escapeHtml(FAULT_LABELS[key])} probability ${pct(p)}">
        <span class="prob-fill" style="display:block;width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="prob-value">${pct(p)}</span></div>`;
  }).join("");

  // Metrics
  const hr = f.harmonic_ratios || {};
  const bands = f.band_energy_ratios || {};
  $("metric-grid").innerHTML = [
    metricCard("RMS", num(f.rms, 4)),
    metricCard("Peak-to-peak", num(f.peak_to_peak, 4)),
    metricCard("Crest factor", num(f.crest_factor, 2)),
    metricCard("Kurtosis", num(f.kurtosis, 2)),
    metricCard("Skewness", num(f.skewness, 2)),
    metricCard("Spectral centroid", num(f.spectral_centroid_hz, 0), "Hz"),
    metricCard("1× ratio", pct(hr.one_x)),
    metricCard("2× ratio", pct(hr.two_x)),
    metricCard("3× ratio", pct(hr.three_x)),
    metricCard("Bearing band", pct(hr.bearing_band)),
    metricCard("Low-band energy", pct(bands.low)),
    metricCard("Mid-band energy", pct(bands.mid)),
    metricCard("High-band energy", pct(bands.high)),
  ].join("");

  // Reasoning + note + checklist
  const reasoning = Array.isArray(d.reasoning) ? d.reasoning : [];
  $("reasoning-list").innerHTML = reasoning.length
    ? reasoning.map((r) => `<li>${escapeHtml(r)}</li>`).join("")
    : "<li>No specific evidence recorded for this result.</li>";
  $("note-text").textContent = d.note || "No triage note was generated for this result.";
  $("note-source").textContent = d.note_source ? `Source: ${d.note_source}` : "Source: local rules";
  const checklist = d.checklist || {};
  $("check-immediate").innerHTML = checklistItems(checklist.immediate);
  $("check-scheduled").innerHTML = checklistItems(checklist.scheduled);
  $("check-safety").innerHTML = checklistItems(checklist.safety);

  // Deep-dive
  $("deepdive-empty").hidden = true;
  $("deepdive-content").hidden = false;
  $("deepdive-context").textContent =
    `Showing ${result.machine_id ?? "machine"} (${result.machine_type ?? ""}) — ${sourceLabel}, ` +
    `${num(result.rpm, 0)} RPM, health ${Math.round(health)}/100 (${severity}).`;
  renderPeaks(f.dominant_peaks);
  if (!$("panel-deepdive").hidden) requestAnimationFrame(drawAllPlots);
}

function renderPeaks(peaks) {
  const list = Array.isArray(peaks) ? peaks.slice(0, 8) : [];
  $("peak-list").innerHTML = list.length
    ? list.map((p) => `<span class="peak-chip"><strong>${num(p.frequency_hz, 1)} Hz</strong> · ${num(p.magnitude, 3)}</span>`).join("")
    : `<span class="muted">No dominant peaks detected.</span>`;
}

/* ---------- plotting ---------- */
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const cssHeight = Number(canvas.getAttribute("height")) || 240;
  const cssWidth = canvas.clientWidth || canvas.parentElement.clientWidth || 800;
  canvas.style.height = `${cssHeight}px`;
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: cssWidth, height: cssHeight };
}
const PLOT_PAD = { left: 58, right: 14, top: 14, bottom: 34 };

function drawAxes(ctx, width, height, xLabel, yLabel) {
  const { left, right, top, bottom } = PLOT_PAD;
  ctx.strokeStyle = "#c3d0dc"; ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(left, top); ctx.lineTo(left, height - bottom); ctx.lineTo(width - right, height - bottom);
  ctx.stroke();
  ctx.fillStyle = "#64748b"; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(xLabel, (left + width - right) / 2, height - 8);
  ctx.save();
  ctx.translate(15, (top + height - bottom) / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0); ctx.restore();
}
function drawTicks(ctx, width, height, xTicks, yTicks) {
  const { left, right, top, bottom } = PLOT_PAD;
  ctx.fillStyle = "#64748b"; ctx.font = "11px sans-serif";
  ctx.strokeStyle = "#e8eef3"; ctx.lineWidth = 1;
  yTicks.forEach(({ frac, label }) => {
    const y = top + (1 - frac) * (height - top - bottom);
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(width - right, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(label, left - 6, y + 4);
  });
  xTicks.forEach(({ frac, label }) => {
    const x = left + frac * (width - left - right);
    ctx.textAlign = "center"; ctx.fillText(label, x, height - bottom + 16);
  });
}
function emptyPlot(canvas, message) {
  const { ctx, width, height } = setupCanvas(canvas);
  ctx.fillStyle = "#64748b"; ctx.font = "14px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(message, width / 2, height / 2);
}
function minMax(values, fallbackMin = 0, fallbackMax = 1) {
  let min = Infinity, max = -Infinity;
  for (const v of values) if (Number.isFinite(v)) { if (v < min) min = v; if (v > max) max = v; }
  if (!Number.isFinite(min)) return [fallbackMin, fallbackMax];
  if (min === max) { min -= 1; max += 1; }
  return [min, max];
}

function drawWaveform() {
  const canvas = $("plot-waveform");
  const wave = currentResult?.plots?.waveform || {};
  const t = Array.isArray(wave.t) ? wave.t : [];
  const y = Array.isArray(wave.y) ? wave.y : [];
  const n = Math.min(t.length, y.length);
  if (n < 2) return emptyPlot(canvas, "No waveform data in this result.");
  const { ctx, width, height } = setupCanvas(canvas);
  const { left, right, top, bottom } = PLOT_PAD;
  const [tMin, tMax] = minMax(t.slice(0, n));
  let [yMin, yMax] = minMax(y.slice(0, n), -1, 1);
  const padY = (yMax - yMin) * 0.08; yMin -= padY; yMax += padY;
  const x = (v) => left + ((v - tMin) / (tMax - tMin)) * (width - left - right);
  const yy = (v) => top + (1 - (v - yMin) / (yMax - yMin)) * (height - top - bottom);
  drawTicks(ctx, width, height,
    [0, .25, .5, .75, 1].map((fr) => ({ frac: fr, label: num(tMin + fr * (tMax - tMin), 2) })),
    [0, .5, 1].map((fr) => ({ frac: fr, label: num(yMin + fr * (yMax - yMin), 2) })));
  if (yMin < 0 && yMax > 0) { // zero line
    ctx.strokeStyle = "#cbd5e1"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(left, yy(0)); ctx.lineTo(width - right, yy(0)); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 1.6; ctx.beginPath();
  for (let i = 0; i < n; i++) { const px = x(t[i]), py = yy(y[i]); i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py); }
  ctx.stroke();
  drawAxes(ctx, width, height, "Time (s)", "Amplitude");
}

function drawFft() {
  const canvas = $("plot-fft");
  const fft = currentResult?.plots?.fft || {};
  const freq = Array.isArray(fft.frequency_hz) ? fft.frequency_hz : [];
  const mag = Array.isArray(fft.magnitude_db) ? fft.magnitude_db : [];
  const base = Array.isArray(fft.baseline_magnitude_db) ? fft.baseline_magnitude_db : [];
  const n = Math.min(freq.length, mag.length);
  if (n < 2) return emptyPlot(canvas, "No spectrum data in this result.");
  const { ctx, width, height } = setupCanvas(canvas);
  const { left, right, top, bottom } = PLOT_PAD;
  const [fMin, fMax] = minMax(freq.slice(0, n));
  let [mMin, mMax] = minMax([...mag.slice(0, n), ...base.slice(0, n)], -80, 0);
  const padM = Math.max(3, (mMax - mMin) * 0.08); mMin -= padM; mMax += padM;
  const x = (v) => left + ((v - fMin) / (fMax - fMin)) * (width - left - right);
  const yy = (v) => top + (1 - (v - mMin) / (mMax - mMin)) * (height - top - bottom);
  drawTicks(ctx, width, height,
    [0, .25, .5, .75, 1].map((fr) => ({ frac: fr, label: num(fMin + fr * (fMax - fMin), 0) })),
    [0, .25, .5, .75, 1].map((fr) => ({ frac: fr, label: num(mMin + fr * (mMax - mMin), 0) })));

  const line = (values, style, dashed) => {
    const count = Math.min(freq.length, values.length);
    if (count < 2) return;
    ctx.strokeStyle = style; ctx.lineWidth = dashed ? 1.5 : 1.8;
    ctx.setLineDash(dashed ? [6, 4] : []); ctx.beginPath();
    for (let i = 0; i < count; i++) {
      if (!Number.isFinite(values[i])) continue;
      const px = x(freq[i]), py = yy(values[i]);
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke(); ctx.setLineDash([]);
  };
  line(base, "#94a3b8", true);
  line(mag, "#0f766e", false);

  // Dominant peak markers: nearest spectrum bin to each reported peak.
  const peaks = (currentResult?.features?.dominant_peaks || []).slice(0, 5);
  ctx.font = "11px sans-serif";
  peaks.forEach((peak) => {
    const pf = Number(peak.frequency_hz);
    if (!Number.isFinite(pf) || pf < fMin || pf > fMax) return;
    let best = 0, bestDiff = Infinity;
    for (let i = 0; i < n; i++) { const diff = Math.abs(freq[i] - pf); if (diff < bestDiff) { bestDiff = diff; best = i; } }
    const px = x(freq[best]), py = yy(mag[best]);
    ctx.fillStyle = "#ea580c";
    ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#9a3412"; ctx.textAlign = px > width - 90 ? "right" : "left";
    ctx.fillText(`${num(pf, 0)} Hz`, px + (px > width - 90 ? -7 : 7), Math.max(top + 10, py - 8));
  });
  drawAxes(ctx, width, height, "Frequency (Hz)", "Magnitude (dB)");
}

const SPECTRO_STOPS = [
  [0.00, [241, 245, 249]], [0.35, [153, 246, 228]], [0.55, [20, 184, 166]],
  [0.78, [245, 158, 11]], [1.00, [220, 38, 38]],
];
function spectroColor(frac) {
  const f = Math.max(0, Math.min(1, frac));
  for (let i = 1; i < SPECTRO_STOPS.length; i++) {
    if (f <= SPECTRO_STOPS[i][0]) {
      const [f0, c0] = SPECTRO_STOPS[i - 1], [f1, c1] = SPECTRO_STOPS[i];
      const k = f1 === f0 ? 0 : (f - f0) / (f1 - f0);
      const mix = c0.map((v, j) => Math.round(v + (c1[j] - v) * k));
      return `rgb(${mix[0]},${mix[1]},${mix[2]})`;
    }
  }
  return "rgb(220,38,38)";
}
function drawSpectrogram() {
  const canvas = $("plot-spectrogram");
  const spec = currentResult?.plots?.spectrogram || {};
  const times = Array.isArray(spec.time_s) ? spec.time_s : [];
  const freqs = Array.isArray(spec.frequency_hz) ? spec.frequency_hz : [];
  const rows = Array.isArray(spec.magnitude_db) ? spec.magnitude_db : [];
  if (!rows.length || !Array.isArray(rows[0]) || !rows[0].length) {
    return emptyPlot(canvas, "No spectrogram data in this result.");
  }
  const { ctx, width, height } = setupCanvas(canvas);
  const { left, right, top, bottom } = PLOT_PAD;
  const plotW = width - left - right, plotH = height - top - bottom;
  const rowCount = rows.length;
  const colCount = Math.max(...rows.map((r) => (Array.isArray(r) ? r.length : 0)));
  let [vMin, vMax] = [Infinity, -Infinity];
  rows.forEach((row) => (row || []).forEach((v) => {
    if (Number.isFinite(v)) { if (v < vMin) vMin = v; if (v > vMax) vMax = v; }
  }));
  if (!Number.isFinite(vMin)) return emptyPlot(canvas, "No spectrogram data in this result.");
  if (vMin === vMax) vMax = vMin + 1;

  const cellW = plotW / colCount, cellH = plotH / rowCount;
  for (let r = 0; r < rowCount; r++) {
    // Row 0 is the lowest frequency; canvas y grows downward, so flip.
    const yPos = top + plotH - (r + 1) * cellH;
    const row = rows[r] || [];
    for (let c = 0; c < row.length; c++) {
      if (!Number.isFinite(row[c])) continue;
      ctx.fillStyle = spectroColor((row[c] - vMin) / (vMax - vMin));
      ctx.fillRect(left + c * cellW, yPos, Math.ceil(cellW), Math.ceil(cellH));
    }
  }
  const [tMin, tMax] = minMax(times);
  const [fMin, fMax] = minMax(freqs);
  drawTicks(ctx, width, height,
    [0, .5, 1].map((fr) => ({ frac: fr, label: num(tMin + fr * (tMax - tMin), 2) })),
    [0, .5, 1].map((fr) => ({ frac: fr, label: num(fMin + fr * (fMax - fMin), 0) })));
  drawAxes(ctx, width, height, "Time (s)", "Frequency (Hz)");
}
function drawAllPlots() {
  if (!currentResult || $("panel-deepdive").hidden) return;
  drawWaveform(); drawFft(); drawSpectrogram();
}

/* ---------- inspection log ---------- */
async function loadHistory() {
  const body = $("log-body");
  $("log-status").textContent = "Loading…";
  try {
    const data = await fetchJson("/api/history");
    const items = Array.isArray(data.items) ? data.items : [];
    $("log-status").textContent = items.length ? `${items.length} inspection${items.length === 1 ? "" : "s"} recorded.` : "";
    if (!items.length) {
      body.innerHTML = `<tr class="empty-row"><td colspan="8">No inspections yet. Run a triage and it will be recorded here.</td></tr>`;
      return;
    }
    body.innerHTML = items.map((item) => {
      const severity = item.severity || "Advisory";
      const source = item.source === "upload" ? "Upload" : `Synthetic · ${humanFault(item.scenario)}`;
      return `<tr>
        <td>${escapeHtml(formatTime(item.created_at))}</td>
        <td><strong>${escapeHtml(item.machine_id ?? "—")}</strong><br><span class="muted">${escapeHtml(item.machine_type ?? "")}</span></td>
        <td>${escapeHtml(source)}</td>
        <td class="num">${escapeHtml(num(item.health_score, 0))}</td>
        <td><span class="badge ${SEVERITY_CLASS[severity] || "sev-advisory"}">${escapeHtml(severity)}</span></td>
        <td>${escapeHtml(humanFault(item.top_fault))}</td>
        <td class="num">${escapeHtml(pct(item.confidence))}</td>
        <td><div class="log-actions">
          <button type="button" class="btn btn-secondary btn-small" data-action="load" data-id="${escapeHtml(item.id)}">Load</button>
          <a class="btn btn-ghost btn-small" href="/api/report/${encodeURIComponent(item.id)}.pdf" download>PDF</a>
          <button type="button" class="btn btn-danger btn-small" data-action="delete" data-id="${escapeHtml(item.id)}">Delete</button>
        </div></td></tr>`;
    }).join("");
  } catch (err) {
    $("log-status").textContent = "";
    body.innerHTML = `<tr class="empty-row"><td colspan="8">Could not load the inspection log: ${escapeHtml(err.message)}</td></tr>`;
  }
}
async function handleLogAction(event) {
  const btn = event.target.closest("[data-action]");
  if (!btn) return;
  const id = btn.dataset.id;
  if (btn.dataset.action === "load") {
    btn.disabled = true;
    try {
      const result = await fetchJson(`/api/history/${encodeURIComponent(id)}`);
      hideError();
      renderResult(result);
      switchTab("triage");
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      showError(`Could not load inspection #${id}: ${err.message}`);
      switchTab("triage");
    } finally { btn.disabled = false; }
  } else if (btn.dataset.action === "delete") {
    if (!window.confirm(`Delete inspection #${id}? This cannot be undone.`)) return;
    btn.disabled = true;
    try {
      await fetchJson(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (currentResult && String(currentResult.id) === String(id)) {
        // Keep showing the loaded result; it simply no longer exists in the log.
      }
      await loadHistory();
    } catch (err) {
      $("log-status").textContent = `Delete failed: ${err.message}`;
      btn.disabled = false;
    }
  }
}

/* ---------- init ---------- */
function init() {
  initTabs();
  document.querySelectorAll(".mode-btn").forEach((btn) =>
    btn.addEventListener("click", () => setMode(btn.dataset.mode)));
  $("scenario").addEventListener("change", updateScenarioDesc);
  $("severity").addEventListener("input", (e) => { $("severity-out").textContent = `${e.target.value}%`; });
  $("file-input").addEventListener("change", (e) => {
    const file = e.target.files[0];
    $("file-chosen").textContent = file ? `${file.name} (${(file.size / 1024).toFixed(1)} KB)` : "";
  });
  $("triage-form").addEventListener("submit", runTriage);
  $("error-dismiss").addEventListener("click", hideError);
  $("refresh-log").addEventListener("click", loadHistory);
  $("log-body").addEventListener("click", handleLogAction);
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(drawAllPlots, 150);
  });
  loadHealth();
  loadScenarios();
  loadHistory();
}
document.addEventListener("DOMContentLoaded", init);
