"use strict";
const $ = (id) => document.getElementById(id);
const state = { config: null, sport: null, upload: null, job: null, poll: null, lastRequest: null };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 1, unit = "") => (v === null || v === undefined || Number.isNaN(v)) ? "—" : `${Number(v).toFixed(d)}${unit}`;
const show = (id, on = true) => { $(id).hidden = !on; };

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* not json */ }
  if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
  return body;
}

// ── boot ────────────────────────────────────────────────────────────────────
async function boot() {
  try {
    state.config = await api("/api/config");
  } catch (e) {
    $("mode-banner").textContent = `Could not reach the server: ${e.message}`;
    $("mode-banner").className = "banner error"; show("mode-banner");
    return;
  }
  const c = state.config;
  const badge = $("mode-badge");
  badge.textContent = c.mode === "live" ? "Live mode" : "Fixture mode";
  badge.className = `badge ${c.mode}`;
  if (c.mode === "fixture") {
    $("mode-banner").innerHTML = "<strong>Fixture mode.</strong> No API key is configured, so no model calls are made. " +
      "You can run the full flow on a <strong>synthetic sample clip</strong> with simulated model replies. " +
      "Your own uploads can be previewed but not analyzed until <code>VLMRUN_API_KEY</code> is set on the server.";
    show("mode-banner");
  }
  if (c.lan_url) {
    $("lan-banner").innerHTML = `<strong>On your phone</strong> (same Wi-Fi): <code>${esc(c.lan_url)}</code>. ` +
      "Film, upload and see the results there. Anyone with this address can use the app while it runs.";
    show("lan-banner");
  }
  if (!c.ffmpeg.ok) {
    $("ffmpeg-banner").textContent = "FFmpeg/ffprobe were not found on the server, so uploads and analysis will fail. Install FFmpeg and restart.";
    show("ffmpeg-banner");
  }
  $("upload-limits").textContent = `Up to ${c.max_upload_mb} MB. MP4/MOV from a phone works.` +
    (c.mode === "live" && c.max_live_seconds ? ` Live analysis is limited to ${Math.round(c.max_live_seconds / 60)} minutes per run (trim longer clips).` : "");
  $("provider-name").textContent = c.provider;
  $("privacy-note").textContent = c.mode === "live"
    ? `Live analysis uploads the (trimmed) video to the model provider, ${c.provider}, for pose estimation and segmentation. The API key stays on the server. The synthetic sample is never sent.`
    : "In fixture mode nothing leaves this server.";
  $("sample-note").textContent = "Synthetic footage with known outcomes; analyzed with simulated model replies.";
  document.querySelectorAll(".sport").forEach(button => { button.disabled = false; });
  await restoreFromUrl();
  await loadRecent();
}

// ── progress: one trend line per analysis, from data/history.jsonl ─────────────
function sparkline(values, w = 220, h = 44) {
  const pts = values.map((v, i) => [i, v]).filter(([, v]) => v !== null && v !== undefined);
  if (pts.length < 2) return "";
  const ys = pts.map(([, v]) => v), lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const X = (i) => 4 + (i / (values.length - 1)) * (w - 8), Y = (v) => h - 4 - ((v - lo) / span) * (h - 8);
  const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
  const dots = pts.map(([i, v]) => `<circle cx="${X(i).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="2.5"></circle>`).join("");
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="trend"><path d="${d}"></path>${dots}</svg>`;
}

async function loadProgress() {
  let data;
  try { data = await api("/api/history"); } catch { return; }
  const rows = Object.entries(data.history).filter(([s, list]) => data.trend[s] && list.length >= 2);
  show("progress", rows.length > 0);
  $("progress-list").innerHTML = rows.map(([sport, list]) => {
    const t = data.trend[sport];
    const values = list.map((r) => r.metrics[t.key]);
    const known = values.filter((v) => v !== null && v !== undefined);
    const last = known[known.length - 1], first = known[0];
    const change = known.length >= 2 ? last - first : null;
    const val = (v) => v === undefined || v === null ? "—" : `${Number(v).toFixed(t.decimals)}${t.unit}`;
    const diff = (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(t.decimals)}${t.unit === "%" ? " pts" : t.unit}`;
    return `<div class="progress-row"><div><strong>${esc(data.names[sport] || sport)}</strong> · ${esc(t.label)}
        <div class="small muted">${list.length} analyses · latest ${val(last)}${change === null ? "" : ` · ${diff(change)} since the first`}</div></div>
      ${sparkline(values)}</div>`;
  }).join("");
}

// ── recent analyses: reopen or delete earlier results ─────────────────────────
async function loadRecent() {
  loadProgress();
  let data;
  try { data = await api("/api/jobs?limit=20"); } catch { return; }
  const list = data.jobs.filter((j) => j.status !== "queued" && j.status !== "running");
  show("recent", list.length > 0);
  $("recent-note").textContent = data.keep_days > 0
    ? `Kept on this computer for ${data.keep_days} days (SPORTS_HELPERS_KEEP_DAYS).`
    : "Kept on this computer until you delete them.";
  const when = (s) => new Date(s * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  $("recent-list").innerHTML = list.map((j) => `<li data-job="${j.id}">
      <div><strong>${esc(j.sport_name)}</strong> · ${esc(j.filename || "clip")}${j.clip_seconds ? ` · ${fmt(j.clip_seconds, 0, " s")}` : ""}
        <span class="muted small">· ${when(j.created)}${j.provider === "fixture" ? " · sample" : ""}</span>
        <div class="small ${j.status === "completed" ? "" : "muted"}">${j.status === "completed" ? esc(j.headline || "Completed")
          : j.status === "failed" ? `Failed: ${esc(j.error || "")}` : "Cancelled"}</div></div>
      <div class="recent-actions">${j.status === "completed" ? `<button class="small" data-open>Open</button>` : ""}
        <button class="small" data-delete aria-label="Delete this analysis">Delete</button></div></li>`).join("");
}

$("recent-list").addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  const li = e.target.closest("li");
  if (!b || !li) return;
  const id = li.dataset.job;
  if (b.hasAttribute("data-open")) {
    leaveTechniqueReview();
    show("step-results", false);
    history.replaceState(null, "", `#job=${id}`);
    await restoreFromUrl();
  } else if (b.hasAttribute("data-delete")) {
    if (!confirm("Delete this analysis and its files?")) return;
    b.disabled = true;
    try { await api(`/api/jobs/${id}`, { method: "DELETE" }); } catch (err) { alert(err.message); }
    await loadRecent();
  }
});

// A reload (or a shared link on the same server) brings back the job in the URL.
async function restoreFromUrl() {
  const m = location.hash.match(/job=([0-9a-f]{32})/);
  if (!m) return;
  try { state.job = await api(`/api/jobs/${m[1]}`); }
  catch { history.replaceState(null, "", location.pathname); return; }
  state.sport = state.job.sport;
  document.querySelectorAll(".sport").forEach((b) => b.classList.toggle("selected", b.dataset.sport === state.sport));
  if (["queued", "running"].includes(state.job.status)) { watchJob(); return; }
  await pollJob();
}

// ── 1. sport ────────────────────────────────────────────────────────────────
document.querySelectorAll(".sport").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".sport").forEach((b) => b.classList.toggle("selected", b === btn));
  state.sport = btn.dataset.sport;
  show("step-upload");
  $("capture-tip").textContent = state.config.sports[state.sport].guidance.join(" ");
  show("capture-tip", ["squat", "standing_jump"].includes(state.sport) && !state.upload);
  if (state.upload) renderSetup();
}));

// ── 2. upload ───────────────────────────────────────────────────────────────
function uploadStatus(text, kind = "") {
  const el = $("upload-status");
  el.textContent = text; el.className = `status ${kind}`; el.hidden = !text;
}

function postWithProgress(url, form, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.upload.onload = () => onProgress(1);
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch { /* not json */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error((body && body.detail) || `${xhr.status} ${xhr.statusText}`));
    };
    xhr.onerror = () => reject(new Error("network error: is the server still running?"));
    xhr.send(form);
  });
}

async function sendFile(file) {
  if (!file) return;
  const mb = (file.size / 2 ** 20).toFixed(1);
  if (file.size > state.config.max_upload_mb * 2 ** 20) {
    uploadStatus(`${file.name} is ${mb} MB; the limit is ${state.config.max_upload_mb} MB. Trim it on the phone first.`, "error");
    return;
  }
  const form = new FormData(); form.append("file", file);
  show("upload-bar");
  try {
    setUpload(await postWithProgress("/api/uploads", form, (f) => {
      $("upload-fill").style.width = `${Math.round(f * 100)}%`;
      uploadStatus(f < 1 ? `Uploading ${file.name}: ${Math.round(f * 100)}% of ${mb} MB`
                         : "Upload complete. Checking the video and preparing a preview…");
    }));
    uploadStatus("");
  } catch (e) { uploadStatus(`Upload failed: ${e.message}`, "error"); }
  show("upload-bar", false);
  $("upload-fill").style.width = "0";
}

$("file").addEventListener("change", (e) => sendFile(e.target.files[0]));
$("record").addEventListener("change", (e) => sendFile(e.target.files[0]));
// On a phone or tablet, offer the camera directly (the "capture" input); desktops keep "browse".
show("record-row", window.matchMedia && window.matchMedia("(pointer: coarse)").matches);
const dz = $("dropzone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
dz.addEventListener("dragleave", () => dz.classList.remove("over"));
dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); sendFile(e.dataTransfer.files[0]); });
$("use-sample").addEventListener("click", async () => {
  if (!state.sport) return;
  uploadStatus("Preparing the synthetic sample clip (the first time takes a few seconds)…");
  try { setUpload(await api(`/api/samples/${state.sport}`, { method: "POST" })); uploadStatus(""); }
  catch (e) { uploadStatus(`Could not prepare the sample: ${e.message}`, "error"); }
});

function setUpload(u) { state.upload = u; state.carrySettings = null; renderSetup(); }

// ── 3. setup ────────────────────────────────────────────────────────────────
function renderSetup() {
  const u = state.upload, c = state.config, sport = state.sport;
  show("capture-tip", false);
  show("step-setup");
  $("preview").src = `/api/uploads/${u.id}/preview`;
  $("clip-info").textContent = `${u.sample_of ? "Synthetic sample · " : ""}${u.filename} · ${u.width}×${u.height} · ${fmt(u.fps, 2)} fps · ${fmt(u.duration, 1)} s`;
  $("trim-start").value = 0; $("trim-start").max = u.duration;
  $("trim-end").value = u.duration.toFixed(1); $("trim-end").max = u.duration;
  updateTrim();
  const spec = c.sports[sport];
  $("guidance").innerHTML = spec.guidance.map((g) => `<li>${esc(g)}</li>`).join("");
  show("settings-title", Object.keys(spec.fields).length > 0);
  $("settings").innerHTML = Object.entries(spec.fields).filter(([, f]) => !f.hidden).map(([key, f]) => {
    let input;
    if (f.type === "choice") {
      input = `<select name="${key}">${f.choices.map((ch, i) => `<option value="${esc(ch)}">${esc((f.labels || [])[i] ?? ch)}</option>`).join("")}</select>`;
    } else {
      input = `<input name="${key}" type="number" step="any" min="${f.min}" max="${f.max}" value="${f.default ?? ""}"${f.optional ? ' placeholder="Auto"' : ""}>`;
    }
    return `<label>${esc(f.label)}${input}${f.help ? `<span class="help">${esc(f.help)}</span>` : ""}</label>`;
  }).join("");
  const wrongSport = u.sample_of && u.sample_of !== sport;
  const blocked = !u.sample_of && c.mode === "fixture";
  show("consent-row", !u.sample_of && c.mode === "live");
  const err = $("setup-error");
  if (wrongSport) { err.textContent = `This is the ${u.sample_of} sample. Choose ${u.sample_of} above, or load the ${sport} sample.`; }
  else if (blocked) { err.textContent = "Fixture mode can only analyze the synthetic sample clip: simulated replies would say nothing about your video. Set VLMRUN_API_KEY on the server to analyze your own footage, or use the sample."; }
  err.hidden = !(wrongSport || blocked);
  $("start").disabled = wrongSport || blocked;
}

function updateTrim() {
  const a = parseFloat($("trim-start").value) || 0, b = parseFloat($("trim-end").value) || state.upload.duration;
  const len = b - a;
  $("trim-len").textContent = len >= 2 ? `${len.toFixed(1)} s selected` : "select at least 2 s";
  refreshEstimate(len);
}

// A rough model-cost estimate for a live run, from this computer's earlier billed runs.
let estimateTimer = null;
function refreshEstimate(seconds) {
  const box = $("cost-estimate");
  const live = state.config.mode === "live" && state.upload && !state.upload.sample_of;
  clearTimeout(estimateTimer);
  if (!live || !(seconds >= 2)) { show("cost-estimate", false); return; }
  estimateTimer = setTimeout(async () => {
    let est = null;
    try { est = (await api(`/api/estimate?sport=${state.sport}&seconds=${seconds.toFixed(1)}`)).estimate; } catch { /* no estimate */ }
    box.textContent = est
      ? `Estimated model cost: about $${est.usd.toFixed(2)} for ${seconds.toFixed(0)} s (about $${est.per_minute.toFixed(2)} per minute, from your last ${est.runs} billed run${est.runs > 1 ? "s" : ""} of this analysis). Re-running a clip already analyzed with the same settings is free.`
      : "No cost estimate yet: it is learned from your own billed runs of this analysis. Calls are billed per frame, so a longer clip costs more.";
    show("cost-estimate");
  }, 250);
}
["trim-start", "trim-end"].forEach((id) => $(id).addEventListener("input", updateTrim));
$("set-start").addEventListener("click", () => { $("trim-start").value = $("preview").currentTime.toFixed(1); updateTrim(); });
$("set-end").addEventListener("click", () => { $("trim-end").value = $("preview").currentTime.toFixed(1); updateTrim(); });
$("change-clip").addEventListener("click", () => {
  state.upload = null; show("step-setup", false); $("file").value = "";
  $("capture-tip").textContent = state.config.sports[state.sport].guidance.join(" ");
  show("capture-tip", ["squat", "standing_jump"].includes(state.sport));
});

$("start").addEventListener("click", () => {
  const settings = {};
  new FormData($("settings")).forEach((v, k) => { settings[k] = v; });
  Object.assign(settings, state.carrySettings || {});   // e.g. a rim fixed by hand, not on the form
  const end = parseFloat($("trim-end").value);
  state.lastRequest = {
    upload_id: state.upload.id, sport: state.sport, settings,
    trim_start: parseFloat($("trim-start").value) || 0,
    trim_end: Number.isFinite(end) && end < state.upload.duration - 0.05 ? end : null,
    consent: $("consent").checked,
  };
  startJob();
});

// ── 4. progress ─────────────────────────────────────────────────────────────
async function startJob() {
  const err = $("setup-error");
  err.hidden = true;
  $("start").disabled = true;
  try {
    state.job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(state.lastRequest) });
  } catch (e) {
    err.textContent = e.message; err.hidden = false; $("start").disabled = false;
    return;
  }
  history.replaceState(null, "", `#job=${state.job.id}`);
  watchJob();
}

function watchJob() {
  leaveTechniqueReview();
  ["step-sport", "step-upload", "step-setup", "step-results", "step-ended"].forEach((id) => show(id, false));
  show("step-progress");
  $("cancel").disabled = false;
  renderProgress(state.job);
  state.poll = setInterval(pollJob, 800);
}

function renderProgress(job) {
  $("bar-fill").style.width = `${Math.round(job.progress * 100)}%`;
  const clock = (s) => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`
    : s >= 60 ? `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, "0")} s` : `${Math.round(s)} s`;
  const timing = job.elapsed_s == null ? "" : ` · ${clock(job.elapsed_s)} so far` +
    (job.eta_s == null ? "" : ` · about ${clock(job.eta_s)} left`);
  $("progress-msg").textContent = `${Math.round(job.progress * 100)}% · ${job.message}${timing}`;
  document.title = `${Math.round(job.progress * 100)}% · Sports Helpers`;   // visible from another tab
  let seen = false;
  $("stage-list").innerHTML = job.stages.map((s) => {
    const active = s.id === job.stage;
    const cls = active ? "active" : (!seen && job.stage ? "done" : "");
    if (active) seen = true;
    return `<li class="${cls}">${esc(s.label)}</li>`;
  }).join("");
}

async function pollJob() {
  let job;
  try { job = await api(`/api/jobs/${state.job.id}`); } catch (e) { $("progress-msg").textContent = `Lost contact with the server: ${e.message}`; return; }
  state.job = job;
  renderProgress(job);
  if (["completed", "failed", "cancelled"].includes(job.status)) {
    clearInterval(state.poll);
    show("step-progress", false);
    document.title = job.status === "completed" ? "✓ Results ready · Sports Helpers"
      : job.status === "failed" ? "✗ Analysis failed · Sports Helpers" : "Sports Helpers";
    if (job.status === "completed") return showResults();
    $("ended-title").textContent = job.status === "cancelled" ? "Analysis cancelled" : "Analysis failed";
    $("ended-msg").textContent = job.status === "cancelled" ? job.message : (job.error || job.message);
    $("ended-msg").className = job.status === "failed" ? "status error" : "status";
    $("retry").hidden = !state.lastRequest;   // a job restored from the URL has no request to repeat
    show("step-ended");
  }
}

$("cancel").addEventListener("click", async () => {
  $("cancel").disabled = true;
  $("progress-msg").textContent = "Cancelling…";
  try { await api(`/api/jobs/${state.job.id}/cancel`, { method: "POST" }); } catch (e) { $("progress-msg").textContent = e.message; }
});
$("retry").addEventListener("click", () => { show("step-ended", false); startJob(); });
const restart = () => { document.title = "Sports Helpers"; state.carrySettings = null; leaveTechniqueReview(); history.replaceState(null, "", location.pathname); ["step-ended", "step-results", "step-progress"].forEach((id) => show(id, false)); show("step-sport"); show("step-upload"); if (state.upload) renderSetup(); loadRecent(); };
$("restart").addEventListener("click", restart);
$("new-analysis").addEventListener("click", restart);

// Arrow keys step the result video by one frame (or "," and "."), paused. The technique
// reviews have their own frame-exact stepping buttons, which the keys press.
document.addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey || $("step-results").hidden) return;
  if (e.target.closest && e.target.closest("input, select, textarea, [contenteditable]")) return;
  const dir = { ArrowLeft: -1, ",": -1, ArrowRight: 1, ".": 1 }[e.key];
  if (!dir) return;
  e.preventDefault();
  if (!$("frame-steps").hidden) { $(dir < 0 ? "previous-frame" : "next-frame").click(); return; }
  const v = $("result-video"), fps = (state.result && state.result.meta && state.result.meta.analysis_video || {}).fps || 30;
  if (!v || !v.duration) return;
  v.pause();
  v.currentTime = Math.min(v.duration, Math.max(0, v.currentTime + dir / fps));
});
// Back to the setup screen with the same clip, trim and settings, to change something and
// analyze again (replies already received are reused from the cache).
$("reanalyze").addEventListener("click", async () => {
  let spec;
  try { spec = await api(`/api/jobs/${state.job.id}/spec`); } catch (err) { alert(err.message); return; }
  if (!spec.upload) { alert("The original upload is no longer kept on this computer. Upload the clip again."); return; }
  leaveTechniqueReview();
  history.replaceState(null, "", location.pathname);
  document.title = "Sports Helpers";
  ["step-ended", "step-results", "step-progress"].forEach((id) => show(id, false));
  state.sport = spec.sport;
  document.querySelectorAll(".sport").forEach((b) => b.classList.toggle("selected", b.dataset.sport === state.sport));
  show("step-sport"); show("step-upload");
  state.upload = spec.upload;
  renderSetup();
  const fields = state.config.sports[state.sport].fields;
  state.carrySettings = Object.fromEntries(Object.entries(spec.settings).filter(([k]) => fields[k] && fields[k].hidden));
  for (const [k, v] of Object.entries(spec.settings)) {
    const el = $("settings").elements[k];
    if (el) el.value = v ?? "";
  }
  $("trim-start").value = spec.trim_start || 0;
  if (spec.trim_end != null) $("trim-end").value = spec.trim_end;
  updateTrim();
  $("step-setup").scrollIntoView({ behavior: "smooth" });
});

$("print-report").addEventListener("click", () => {
  $("print-footer").textContent = `Sports Helpers · ${$("results-title").textContent} · printed ${new Date().toLocaleString()}` +
    (location.hash ? ` · ${location.origin}/${location.hash}` : "");
  window.print();
});

// ── 5. results ──────────────────────────────────────────────────────────────
async function showResults() {
  let r;
  try { r = await api(`/api/jobs/${state.job.id}/result`); state.result = r; }
  catch (e) { $("ended-title").textContent = "Could not load results"; $("ended-msg").textContent = e.message; show("step-ended"); return; }
  leaveTechniqueReview();
  const squat = r.sport === "squat", jump = r.sport === "standing_jump", technique = squat || jump;
  show("step-sport", !technique); show("step-upload", !technique);
  show("step-setup", false);
  show("step-results");
  $("step-results").classList.toggle("technique-results", technique);
  $("results-title").textContent = jump ? "Standing jump technique review" : squat ? "Squat technique review" : "Results";
  for (const id of ["technique-overview", "footage-heading", "frame-caption", "set-summary"]) show(id, technique);
  show("targets-panel", squat);
  show("jump-targets", jump);
  show("tiles", !technique);
  show("event-help", !technique);
  show("sim-banner", !technique && !!r.meta.simulated);
  show("technique-sim", technique && !!r.meta.simulated);
  const file = (n) => r.files.find((f) => f.name === n);
  const trim0 = r.meta.trim.start_s || 0;
  const vid = $("result-video");
  const v = file(`${r.sport}_annotated.mp4`);
  if (!technique) vid.src = v ? `${v.url}?inline=1` : "";
  const seek = (t, lead = 0.3, play = true) => {
    vid.currentTime = Math.max(0, t - trim0 - lead);
    if (play) vid.play().catch(() => {}); else vid.pause();
  };
  $("warnings").innerHTML = (r.warnings || []).map((w) => `<div class="warn-item">⚠ ${esc(w)}</div>`).join("");
  if (r.sport === "basketball") renderBasketball(r, file, seek);
  else if (jump) activeTechniqueReview = openJumpReview(r, file, state.job.id);
  else if (squat) activeTechniqueReview = openSquatReview(r, file, state.job.id);
  else renderRunning(r, file, seek);
  const cost = r.meta && r.meta.cost_usd;
  const total = cost && typeof cost === "object" ? cost.total : cost;
  show("run-cost", Boolean(r.meta) && r.meta.provider !== "fixture" && total != null);
  if (total != null) $("run-cost").textContent = total > 0 ? `Model cost of this run: $${Number(total).toFixed(3)}.`
    : "Model cost of this run: $0 (all replies came from the cache).";
  $("downloads").innerHTML = r.files.map((f) => `<li><a href="${f.url}">${esc(f.name)}</a> <span class="muted small">${(f.bytes / 1024).toFixed(0)} KB</span></li>`).join("");
  if (r.files.length > 1) {
    $("downloads").insertAdjacentHTML("afterbegin", `<li><a href="/api/jobs/${state.job.id}/bundle.zip"><strong>Everything (zip)</strong></a></li>`);
  }
  $("step-results").scrollIntoView({ behavior: "smooth" });
}

const tile = (k, v, d = "", cls = "") => `<div class="tile ${cls}"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="d">${d}</div></div>`;

// ── Fix the rim: click the rim's two edges on the frame, then re-analyze with that rim ──
function openRimPicker(r, frameFile) {
  const box = $("rim-picker");
  const own = (r.meta.settings || {}).rim_override;
  const live = state.config.mode === "live" && r.meta.provider !== "fixture";
  box.innerHTML = `<h3>Fix the rim</h3>
    <p class="small">Click the <strong>left edge</strong> of the rim, then its <strong>right edge</strong>, at the height of the rim's front lip. The clip is then analyzed again with this rim; replies already received are reused.</p>
    <div class="rim-stage"><img id="rim-frame" src="${frameFile.url}?inline=1" alt="The frame the rim was read on"><svg id="rim-marks"></svg></div>
    <p class="small" id="rim-readout" role="status">No points yet.</p>
    ${live ? `<label class="consent"><input type="checkbox" id="rim-consent"> <span>Analyzing again may make a few billed calls (most replies come from the cache).</span></label>` : ""}
    <div class="row"><button class="primary small" type="button" id="rim-apply" disabled>Re-analyze with this rim</button>
      <button class="small" type="button" id="rim-reset">Clear points</button>
      ${own ? `<button class="small" type="button" id="rim-auto">Use the automatic rim again</button>` : ""}
      <button class="small" type="button" id="rim-close">Close</button></div>`;
  show("rim-picker");
  const img = $("rim-frame"), marks = $("rim-marks");
  let pts = [];
  const draw = () => {
    const w = img.naturalWidth, h = img.naturalHeight;
    marks.setAttribute("viewBox", `0 0 ${w} ${h}`);
    let svg = pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${Math.max(2, w / 160)}"></circle>`).join("");
    if (pts.length === 2) {
      const [[x1, y1], [x2, y2]] = pts, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, rw = Math.abs(x2 - x1);
      svg += `<ellipse cx="${cx}" cy="${cy}" rx="${rw / 2}" ry="${Math.max(2, rw * 0.12)}"></ellipse><line x1="${cx - rw}" x2="${cx + rw}" y1="${cy}" y2="${cy}"></line>`;
      $("rim-readout").textContent = `Rim center (${cx.toFixed(0)}, ${cy.toFixed(0)}) px, ${rw.toFixed(0)} px wide.`;
    } else {
      $("rim-readout").textContent = pts.length ? "Now click the right edge of the rim." : "No points yet.";
    }
    marks.innerHTML = svg;
    $("rim-apply").disabled = pts.length !== 2 || Math.abs(pts[1][0] - pts[0][0]) < 4;
  };
  img.addEventListener("load", draw);
  img.addEventListener("click", (e) => {
    const rect = img.getBoundingClientRect();
    const x = (e.clientX - rect.left) * img.naturalWidth / rect.width, y = (e.clientY - rect.top) * img.naturalHeight / rect.height;
    pts = pts.length >= 2 ? [[x, y]] : [...pts, [x, y]];
    draw();
  });
  $("rim-reset").onclick = () => { pts = []; draw(); };
  $("rim-close").onclick = () => show("rim-picker", false);
  const rerun = async (rimText) => {
    const consent = live ? $("rim-consent").checked : false;
    if (live && !consent) { $("rim-readout").textContent = "Tick the box above to allow the new analysis."; return; }
    try {
      leaveTechniqueReview();
      state.job = await api(`/api/jobs/${state.job.id}/rerun`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ settings: { rim_override: rimText }, consent }) });
      history.replaceState(null, "", `#job=${state.job.id}`);
      show("step-results", false);
      watchJob();
    } catch (err) { $("rim-readout").textContent = `Could not start the new analysis: ${err.message}`; }
  };
  $("rim-apply").onclick = () => {
    const [[x1, y1], [x2, y2]] = pts;
    rerun(`${((x1 + x2) / 2).toFixed(1)},${((y1 + y2) / 2).toFixed(1)},${Math.abs(x2 - x1).toFixed(1)}`);
  };
  if (own) $("rim-auto").onclick = () => rerun("");
  box.scrollIntoView({ behavior: "smooth" });
}

// Form: projected elbow at the set point and at release, and motion-to-release time, for
// makes against misses (side-on shots with the values measured; from 4 such shots).
function shotForm(shots) {
  const usable = shots.filter((s) => !s.added && (s.result === "make" || s.result === "miss") && s.side_on);
  const take = (list, key) => list.map((s) => s[key]).filter((v) => v !== null && v !== undefined);
  const timing = (s) => (s.motion_s != null && s.release_s != null && s.release_s > s.motion_s) ? s.release_s - s.motion_s : null;
  const withTiming = usable.map((s) => ({ ...s, motion_to_release_s: timing(s) }));
  if (take(withTiming, "elbow_release_projected_deg").length < 4) return [];
  const median = (xs) => { if (!xs.length) return null; const v = [...xs].sort((a, b) => a - b), m = Math.floor(v.length / 2); return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; };
  const sd = (xs) => { if (xs.length < 2) return null; const mu = xs.reduce((a, b) => a + b, 0) / xs.length; return Math.sqrt(xs.reduce((a, b) => a + (b - mu) ** 2, 0) / (xs.length - 1)); };
  const metrics = [["Elbow at set (°)", "elbow_set_projected_deg", 0], ["Elbow at release (°)", "elbow_release_projected_deg", 0],
    ["Motion start to release (s)", "motion_to_release_s", 2]];
  const makes = withTiming.filter((s) => s.result === "make"), misses = withTiming.filter((s) => s.result === "miss");
  return metrics.map(([label, key, d]) => ({ label, decimals: d,
    makes: median(take(makes, key)), misses: median(take(misses, key)), spread: sd(take(withTiming, key)),
    n: take(withTiming, key).length }));
}

// Makes and FG% by estimated distance (court spots are estimates from one camera).
function shotZones(shots) {
  const counted = shots.filter((s) => s.result !== "not_a_shot" && !s.added && (s.counted !== false || ["make", "miss"].includes(s.reviewed)));
  const zones = [["Under 3 m", (s) => s.distance_m_estimate < 3], ["3–5 m", (s) => s.distance_m_estimate < 5],
    ["5 m to the arc", () => true]];
  const rows = [["Threes", []], ...zones.map(([name]) => [name, []]), ["No court spot", []]];
  for (const s of counted) {
    if (s.distance_m_estimate === null || s.distance_m_estimate === undefined) { rows[rows.length - 1][1].push(s); continue; }
    if (s.three_point_estimate) { rows[0][1].push(s); continue; }
    const i = zones.findIndex(([, test]) => test(s));
    rows[1 + i][1].push(s);
  }
  return rows.filter(([, list]) => list.length).map(([name, list]) => ({ name, shots: list.length,
    makes: list.filter((s) => s.result === "make").length,
    judged: list.filter((s) => s.result === "make" || s.result === "miss").length }));
}

// FG% per block of 10 counted shots, in time order, for long sessions (20+ shots).
function shotBlocks(shots, size = 10) {
  const counted = shots.filter((s) => s.result !== "not_a_shot" && (s.counted !== false || ["make", "miss"].includes(s.reviewed)))
    .sort((a, b) => (a.release_s ?? 0) - (b.release_s ?? 0));
  if (counted.length < 2 * size) return [];
  const out = [];
  for (let i = 0; i < counted.length; i += size) {
    const part = counted.slice(i, i + size);
    if (part.length < size / 2 && out.length) {   // a short tail joins the last block
      const last = out[out.length - 1];
      part.forEach((s) => { last.makes += s.result === "make"; last.judged += s.result === "make" || s.result === "miss"; });
      last.last += part.length; last.end = part[part.length - 1].release_s ?? last.end;
      continue;
    }
    out.push({ first: i + 1, last: i + part.length, start: part[0].release_s ?? 0, end: part[part.length - 1].release_s ?? 0,
      makes: part.filter((s) => s.result === "make").length,
      judged: part.filter((s) => s.result === "make" || s.result === "miss").length });
  }
  return out;
}

function renderBasketball(r, file, seek) {
  const s = r.stats;
  $("tiles").innerHTML = [
    tile("Shots found", s.attempts, [s.added_by_you ? `${s.added_by_you} added by you` : "",
      s.possible_non_shots ? `${s.possible_non_shots} possible non-shot(s) not counted` : ""].filter(Boolean).join("; ")),
    tile("Makes", s.makes, "", "make"),
    tile("Misses", s.misses, "", "miss"),
    tile("Unknown", s.unknown, "not judged; not misses", "unknown"),
    tile("FG%", s.fg_pct === null ? "—" : `${Math.round(s.fg_pct * 100)}%`,
      `${s.makes} makes ÷ ${s.judged} judged (makes + misses)${s.unknown ? `; ${s.unknown} unknown excluded` : ""}` +
      (s.reviewed ? `; includes ${s.reviewed} call(s) you corrected` : "")),
  ].join("");
  const ag = r.agreement;
  if (ag && (ag.marked || ag.added)) {
    $("tiles").insertAdjacentHTML("beforeend", `<p class="small muted wide" id="agreement">Your review: the app agreed with you on ${ag.agreed} of ${ag.marked} shot(s) you marked` +
      (ag.wrong ? `, called ${ag.wrong} wrong` : "") + (ag.unknown_resolved ? `, left ${ag.unknown_resolved} unknown that you decided` : "") +
      (ag.added ? `; it missed ${ag.added} shot(s) you added` : "") + ". (python -m basketball.evaluate totals this over all your reviewed clips.)</p>");
  }
  $("timeline-title").textContent = "Shot timeline";
  const clipEnd = (r.meta.trim.start_s || 0) + r.meta.analysis_video.n_frames / r.meta.analysis_video.fps;
  const addForm = `<form class="add-shot" id="add-shot">
      <strong>Add a missed shot</strong> <span class="muted small">for a shot the analysis did not find</span>
      <label>Time (s) <input name="time" type="number" step="0.1" min="${fmt(r.meta.trim.start_s || 0, 1)}" max="${fmt(clipEnd, 1)}" required></label>
      <label>Outcome <select name="outcome"><option value="make">Make</option><option value="miss">Miss</option></select></label>
      <button class="small" type="submit">Add shot</button>
      <button class="small" type="button" id="add-shot-now">Use video time</button>
      <span class="small" id="add-shot-msg" role="status"></span></form>`;
  const addedRow = (sh) => `<div class="event added" data-t="${sh.release_s}"><div class="t">${fmt(sh.release_s, 1)} s</div>
      <div><strong>Added by you</strong> <span class="pill ${sh.result}">${sh.result.toUpperCase()}</span>
      <span class="review small"><button class="small" type="button" data-remove="${sh.added_id}">Remove</button></span>
      <ul>${sh.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}<li>counted in attempts and FG%</li></ul></div></div>`;
  $("timeline").innerHTML = addForm + (r.shots.length ? r.shots.map((sh) => {
    if (sh.added) return addedRow(sh);
    const extra = [];
    if (sh.distance_ft_estimate !== null) extra.push(`~${sh.distance_ft_estimate} ft (estimate)${sh.three_point_estimate ? ", likely a three" : ""}`);
    if (sh.side_on && sh.elbow_set_projected_deg !== null) extra.push(`projected elbow ${fmt(sh.elbow_set_projected_deg, 0)}° set → ${fmt(sh.elbow_release_projected_deg, 0)}° release`);
    if (sh.release_method === "pose") extra.push("release time from pose (ball not seen leaving the hand)");
    const label = (res) => res === "not_a_shot" ? "NOT A SHOT" : res.toUpperCase();
    const pillClass = (res) => res === "not_a_shot" ? "notshot" : res;
    const auto = sh.auto_result || sh.result;
    const head = sh.reviewed
      ? `<span class="pill ${pillClass(sh.result)}">${label(sh.result)}</span> <span class="muted small">your call · auto: ${label(auto)} (${esc(sh.auto_reason || sh.reason)})</span>`
      : `<span class="pill ${pillClass(sh.result)}">${label(sh.result)}</span> ${esc(sh.reason)}`;
    const opts = [["", `Auto (${label(auto).toLowerCase()})`], ["make", "Make"], ["miss", "Miss"], ["not_a_shot", "Not a shot"]]
      .map(([v, t]) => `<option value="${v}"${(sh.reviewed || "") === v ? " selected" : ""}>${t}</option>`).join("");
    const uncounted = sh.counted === false && !["make", "miss"].includes(sh.reviewed);
    if (uncounted) extra.push("not counted in attempts or FG% unless you mark it make or miss");
    return `<div class="event${sh.reviewed ? " reviewed" : ""}${uncounted ? " notshot" : ""}" data-t="${sh.release_s}"><div class="t">${fmt(sh.release_s, 1)} s</div>
      <div><strong>Shot ${sh.shot}</strong> ${head}
      <label class="review small">Your call <select data-shot="${sh.shot}">${opts}</select></label>
      <ul>${sh.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}${extra.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></div></div>`;
  }).join("") + (r.not_shots || []).map((d) => `<div class="event notshot" data-t="${d.hands_up_s}"><div class="t">${fmt(d.hands_up_s, 1)} s</div>
      <div><span class="pill notshot">NOT A SHOT</span> ${esc(d.reason.replace(/^not a shot: /, ""))}
      <ul>${d.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}<li>not counted in attempts or FG%</li></ul></div></div>`).join("")
    : '<p class="muted" style="padding:10px">No shots were detected. If the clip has shots, add them above.</p>');
  $("timeline").querySelectorAll(".event").forEach((el) => el.addEventListener("click", (e) => {
    if (!e.target.closest(".review")) seek(parseFloat(el.dataset.t));
  }));
  const form = $("add-shot");
  $("add-shot-now").addEventListener("click", () => {
    const v = $("result-video");
    form.time.value = ((r.meta.trim.start_s || 0) + (v ? v.currentTime : 0)).toFixed(1);
  });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const button = form.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      await api(`/api/jobs/${state.job.id}/added-shots`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ time_s: parseFloat(form.time.value), outcome: form.outcome.value }) });
      await showResults();
    } catch (err) { $("add-shot-msg").textContent = `Could not add the shot: ${err.message}`; button.disabled = false; }
  });
  $("timeline").querySelectorAll("[data-remove]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      await api(`/api/jobs/${state.job.id}/added-shots/${b.dataset.remove}`, { method: "DELETE" });
      await showResults();
    } catch (err) { alert(`Could not remove the shot: ${err.message}`); b.disabled = false; }
  }));
  $("timeline").querySelectorAll(".review select").forEach((sel) => sel.addEventListener("change", async () => {
    sel.disabled = true;
    try {
      await api(`/api/jobs/${state.job.id}/shot-review`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ shot: parseInt(sel.dataset.shot, 10), outcome: sel.value || null }) });
      await showResults();
    } catch (err) { alert(`Could not save your call: ${err.message}`); sel.disabled = false; }
  }));
  const blocks = shotBlocks(r.shots);
  const zones = shotZones(r.shots);
  const formRows = shotForm(r.shots);
  const chart = file("shot_chart.png"), paths = file("ball_paths.png"), rim = file("hoop_check.png");
  $("charts").innerHTML =
    (chart ? `<figure><img src="${chart.url}?inline=1" alt="Shot chart"><figcaption>Shot chart. Locations are <strong>estimates</strong> from a single camera, scaled by the shooter height and field-of-view settings. Hollow amber = unknown.</figcaption></figure>` : "") +
    (paths ? `<figure><img src="${paths.url}?inline=1" alt="Ball paths at the hoop"><figcaption>Every tracked ball path against the rim line: what each call was read from.</figcaption></figure>` : "") +
    (formRows.length ? `<figure class="wide" id="shot-form"><table class="steps"><thead><tr><th>Form (projected, side-on shots)</th><th>Makes</th><th>Misses</th><th>Spread (SD)</th><th>Shots</th></tr></thead>
      <tbody>${formRows.map((f) => `<tr><td>${esc(f.label)}</td><td>${fmt(f.makes, f.decimals)}</td><td>${fmt(f.misses, f.decimals)}</td><td>${fmt(f.spread, f.decimals)}</td><td>${f.n}</td></tr>`).join("")}</tbody></table>
      <figcaption>Form consistency: medians for makes and misses, and how much each value varies across shots (smaller is more repeatable). Elbow angles are 2D projections in the image, not anatomical joint angles; a big gap between makes and misses is worth watching on the video.</figcaption></figure>` : "") +
    (zones.length > 1 ? `<figure class="wide" id="shot-zones"><table class="steps"><thead><tr><th>Distance (estimate)</th><th>Shots</th><th>Makes</th><th>Judged</th><th>FG%</th></tr></thead>
      <tbody>${zones.map((z) => `<tr><td>${esc(z.name)}</td><td>${z.shots}</td><td>${z.makes}</td><td>${z.judged}</td><td>${z.judged ? `${Math.round(100 * z.makes / z.judged)}%` : "—"}</td></tr>`).join("")}</tbody></table>
      <figcaption>By distance: from each shot's estimated court spot (one camera, scaled by the shooter height and field of view), so treat the bands as rough. Shots you added have no court spot and are not listed here.</figcaption></figure>` : "") +
    (blocks.length ? `<figure class="wide" id="shot-blocks"><table class="steps"><thead><tr><th>Shots</th><th>Time</th><th>Makes</th><th>Judged</th><th>FG%</th></tr></thead>
      <tbody>${blocks.map((b) => `<tr data-t="${b.start}"><td>${b.first}–${b.last}</td><td>${fmt(b.start, 0)}–${fmt(b.end, 0)} s</td><td>${b.makes}</td><td>${b.judged}</td>
        <td>${b.judged ? `${Math.round(100 * b.makes / b.judged)}%` : "—"}</td></tr>`).join("")}</tbody></table>
      <figcaption>Shooting over time: every 10 counted shots in order (your own calls and added shots included). Unknown shots count in the block but not in its FG%.</figcaption></figure>` : "") +
    (rim ? `<figure><img src="${rim.url}?inline=1" alt="Rim check"><figcaption><strong>Rim check: does this outline sit on the rim?</strong> The orange outline and the white rim line are where the app thinks the rim is, on the frame the hoop was found in. If they sit on the net or beside the rim, the make/miss calls on this clip cannot be trusted.${file("hoop_frame.jpg") ? ` <button class="small" type="button" id="fix-rim">Fix the rim</button>` : ""}</figcaption></figure>` : "") +
    `<div id="rim-picker" class="wide" hidden></div>`;
  if (file("hoop_frame.jpg")) $("fix-rim").addEventListener("click", () => openRimPicker(r, file("hoop_frame.jpg")));
  // The pictures first (shot chart, ball paths, rim check), then the tables.
  ["shot-form", "shot-zones", "shot-blocks"].forEach((id) => { if ($(id)) $("charts").appendChild($(id)); });
  if (blocks.length) $("shot-blocks").querySelectorAll("tr[data-t]").forEach((tr) => tr.addEventListener("click", () => seek(parseFloat(tr.dataset.t))));
  $("limits").innerHTML = "<strong>Limits.</strong> One shooter, one ball, a still camera. Shots are found from the pose, so a shot out of frame is missed. " +
    "Unknown means the ball track could not support a call (for example the ball was lost after crossing the rim); it is excluded from FG%, and it neither extends nor breaks a streak. " +
    "Court distance is an estimate. Elbow angles are 2D projections in the image, shown for side-on shots only, and are not anatomical joint angles.";
}

function renderRunning(r, file, seek) {
  const s = r.summary;
  const conf = { ok: "", low: "low confidence", none: "not measurable" }[s.cadence_confidence];
  const knee = (f) => s.knee_flexion_at_strike_deg[f] ? `${fmt(s.knee_flexion_at_strike_deg[f].mean, 1)}°` : "—";
  $("tiles").innerHTML = [
    tile("Cadence", s.cadence_spm === null ? "—" : `${fmt(s.cadence_spm, 1)}<small> spm</small>`, `${s.strides_measured} strides${conf ? ` · ${conf}` : ""}`, s.cadence_confidence === "ok" ? "" : "unknown"),
    tile("Foot strikes", s.steps, `${s.steps_per_foot.left} left · ${s.steps_per_foot.right} right`),
    tile("Step time", fmt(s.mean_step_seconds, 3, " s")),
    tile("Stride time", fmt(s.mean_stride_seconds, 3, " s"), `variability ${fmt((s.stride_seconds_sd ?? NaN) * 1000, 0, " ms")}`),
    tile("Contact (proxy)", `${fmt(s.contact_seconds.left, 2)} / ${fmt(s.contact_seconds.right, 2)}`, "left / right, s"),
    tile("Knee near strike", `${knee("left")} / ${knee("right")}`, "projected 2D, left / right"),
  ].join("");
  $("timeline-title").textContent = "Step timeline";
  $("timeline").innerHTML = `<table class="steps"><thead><tr><th>#</th><th>foot</th><th>strike s</th><th>step s</th><th>stride s</th><th>contact s</th><th>knee °</th></tr></thead><tbody>${
    r.steps.map((st) => `<tr data-t="${st.time}"><td>${st.number}</td><td><span class="pill ${st.foot}">${st.foot}</span></td><td>${fmt(st.time, 2)}</td><td>${fmt(st.step_interval, 3)}</td><td>${fmt(st.stride_seconds, 3)}</td><td>${fmt(st.contact_seconds, 3)}</td><td>${fmt(st.knee_flexion_deg, 1)}</td></tr>`).join("")
  }</tbody></table><p class="muted small" style="padding:6px 10px">— = not measured (cut off by a tracking gap or the clip end, or not fully observed).</p>`;
  $("timeline").querySelectorAll("tr[data-t]").forEach((el) => el.addEventListener("click", () => seek(parseFloat(el.dataset.t))));
  $("charts").innerHTML = `<figure class="wide">${clearanceSvg(r)}<figcaption>Ankle clearance in leg lengths. Triangles mark detected strikes; grey bands are tracking gaps, which are left as gaps rather than interpolated. Click to jump the video.</figcaption></figure>`;
  if (r.windows && r.windows.length) {
    const ws = r.windows_summary;
    const drift = ws ? `Cadence went from ${fmt(ws.first_spm, 0)} to ${fmt(ws.last_spm, 0)} spm (${ws.change_spm >= 0 ? "+" : ""}${fmt(ws.change_spm, 0)}) between the first and the last measured ${fmt(ws.window_s, 0)} s window.` : "";
    $("charts").insertAdjacentHTML("beforeend", `<figure class="wide" id="cadence-windows"><table class="steps">
      <thead><tr><th>Window</th><th>From</th><th>Cadence</th><th>Strides</th><th>Contact (proxy)</th><th>Left / right</th><th>Asymmetry</th></tr></thead>
      <tbody>${r.windows.map((w, i) => `<tr data-t="${w.start_s}"><td>${i + 1}</td><td>${fmt(w.start_s, 0)}–${fmt(w.end_s, 0)} s</td>
        <td>${w.cadence_spm === null ? "not measured" : `${fmt(w.cadence_spm, 0)} spm`}</td><td>${w.strides}</td>
        <td>${w.contact_s === null ? "—" : fmt(w.contact_s, 3, " s")}</td>
        <td>${w.contact_left_s == null || w.contact_right_s == null ? "—" : `${fmt(w.contact_left_s, 3)} / ${fmt(w.contact_right_s, 3)} s`}</td>
        <td>${w.contact_asymmetry_pct == null ? "—" : fmt(w.contact_asymmetry_pct, 1, " %")}</td></tr>`).join("")}</tbody></table>
      <figcaption>Cadence over time: 120 ÷ mean same-foot stride within each window. A window with fewer than 3 strides (a pause or a tracking gap) is not measured. Asymmetry is the left–right difference in contact time as a share of their mean; contact is a proxy from the ankle, and the far leg is often tracked less well, so compare windows rather than reading one value. ${drift} Click a row to jump the video.</figcaption></figure>`);
    $("cadence-windows").querySelectorAll("tr[data-t]").forEach((tr) => tr.addEventListener("click", () => seek(parseFloat(tr.dataset.t))));
  }
  const svg = $("charts").querySelector("svg");
  svg.addEventListener("click", (e) => {
    const box = svg.getBoundingClientRect(), x = (e.clientX - box.left) / box.width * 1000;
    const t = svg._t0 + (x - 50) / 930 * (svg._t1 - svg._t0);
    seek(t + 0.3);
  });
  $("limits").innerHTML = "<strong>Limits.</strong> One runner, filmed from the side with both ankles visible. Cadence = 120 ÷ mean same-foot stride time. " +
    "COCO-17 keypoints have no heel or toe, so foot-strike type (heel/forefoot), pronation and treadmill speed are not measured. " +
    "Contact time is time under a clearance threshold (a proxy). Knee angles are projected into the image plane and are not anatomical measurements.";
}

function clearanceSvg(r) {
  const c = r.chart, W = 1000, H = 260, L = 50, R = 20, T = 14, B = 30;
  const t0 = c.time[0], t1 = c.time[c.time.length - 1];
  const all = [...c.clearance.left, ...c.clearance.right].filter((v) => v !== null);
  const ymax = Math.max(0.1, ...all) * 1.08;
  const X = (t) => L + (t - t0) / (t1 - t0 || 1) * (W - L - R);
  const Y = (v) => T + (1 - v / ymax) * (H - T - B);
  const line = (vals) => { let d = "", pen = false; vals.forEach((v, i) => { if (v === null) { pen = false; return; } d += `${pen ? "L" : "M"}${X(c.time[i]).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; }); return d; };
  const gaps = (vals) => { let out = "", start = null; vals.forEach((v, i) => { if (v === null && start === null) start = i; if ((v !== null || i === vals.length - 1) && start !== null) { out += `<rect x="${X(c.time[start])}" y="${T}" width="${Math.max(2, X(c.time[i]) - X(c.time[start]))}" height="${H - T - B}" fill="#adb5bd" opacity=".25"/>`; start = null; } }); return out; };
  const ticks = []; for (let t = Math.ceil(t0); t <= t1; t += Math.max(1, Math.round((t1 - t0) / 10))) ticks.push(`<line x1="${X(t)}" x2="${X(t)}" y1="${H - B}" y2="${H - B + 4}" stroke="currentColor"/><text x="${X(t)}" y="${H - 8}" font-size="11" text-anchor="middle" fill="currentColor">${t}s</text>`);
  const marks = r.steps.map((s) => `<path d="M${X(s.time) - 5},${Y(c.contact_level) - 9}h10l-5,9z" fill="var(--${s.foot})"/>`).join("");
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Ankle clearance chart" style="color:var(--muted);cursor:pointer">
    ${gaps(c.clearance.left)}${gaps(c.clearance.right)}
    <line x1="${L}" x2="${W - R}" y1="${Y(c.contact_level)}" y2="${Y(c.contact_level)}" stroke="currentColor" stroke-dasharray="4 4"/>
    <path d="${line(c.clearance.left)}" fill="none" stroke="var(--left)" stroke-width="1.6"/>
    <path d="${line(c.clearance.right)}" fill="none" stroke="var(--right)" stroke-width="1.6"/>
    ${marks}<line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" stroke="currentColor"/>${ticks.join("")}
    <text x="${L}" y="${T + 10}" font-size="11" fill="var(--left)">left ankle</text><text x="${L + 70}" y="${T + 10}" font-size="11" fill="var(--right)">right ankle</text>
    <text x="${W - R}" y="${Y(c.contact_level) - 4}" font-size="11" text-anchor="end" fill="currentColor">strike threshold</text></svg>`;
  setTimeout(() => { const el = $("charts").querySelector("svg"); if (el) { el._t0 = t0; el._t1 = t1; } });
  return svg;
}

boot();
