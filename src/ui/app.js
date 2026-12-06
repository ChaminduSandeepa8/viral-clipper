const state = {
  category: "gaming_cam",
  categoryLockedByUser: false,
  lastSessionUrl: "",
  info: null,
  candidates: [],
  selectedIndices: new Set(),
  lastBatchId: null,
  batches: [],
  activeBatchId: null,
  activeBatchClips: [],
  activeClip: null,
  jobStatus: "idle",
  logSeq: 0,
  pollTimer: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function toast(msg, isError = false) {
  const box = $("toast-container");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function formatDuration(sec) {
  const total = Math.max(0, Math.round(Number(sec) || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return h > 0
    ? `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`
    : `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function tsToSeconds(ts) {
  const parts = String(ts || "").trim().split(":").map((p) => parseFloat(p));
  if (parts.some(Number.isNaN)) return 0;
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  return parts[0] || 0;
}

/* ---------------- Tab Navigation ---------------- */
function switchTab(tabName) {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-view").forEach((v) => {
    v.classList.toggle("active", v.id === `tab-${tabName}`);
  });
  if (tabName === "library") loadBatches();
  if (tabName === "settings") loadSettingsTab();
}

/* ---------------- System Telemetry ---------------- */
async function loadTelemetry() {
  try {
    const sys = await api("/api/system/status");
    if (sys.gpu) {
      $("tele-gpu").textContent = `${sys.gpu.name.replace("NVIDIA GeForce ", "")} · ${sys.nvenc ? "NVENC" : "CPU"} (${sys.gpu.vram_used_mb}/${sys.gpu.vram_total_mb}MB)`;
      $("tele-gpu").className = "tele-pill ok";
    } else {
      $("tele-gpu").textContent = `Encoder: ${sys.nvenc ? "NVENC" : "libx264"}`;
      $("tele-gpu").className = "tele-pill";
    }
    $("tele-ram").textContent = `RAM: ${sys.mem.available_gb}/${sys.mem.total_gb} GB free`;
    $("tele-ram").className = `tele-pill ${sys.mem.available_gb > 3 ? "ok" : "warn"}`;
    $("tele-disk").textContent = `Disk: ${sys.disk_free_gb} GB free`;
    $("tele-disk").className = `tele-pill ${sys.disk_free_gb > 5 ? "ok" : "warn"}`;
    $("tele-gemini").textContent = sys.credentials.gemini ? "Gemini: Ready" : "Gemini: Key Missing";
    $("tele-gemini").className = `tele-pill ${sys.credentials.gemini ? "ok" : "warn"}`;
    $("cache-size-text").textContent = `work/: ${sys.work_mb} MB | output/: ${sys.output_mb} MB`;

    const azRow = $("azure-status-row");
    if (azRow) {
      azRow.innerHTML = [
        `<span class="badge ${sys.credentials.azure_vm ? "badge-green" : "badge-amber"}">Azure VM: ${sys.credentials.azure_vm ? "Configured" : "Not Set"}</span>`,
        `<span class="badge ${sys.credentials.youtube_oauth ? "badge-green" : "badge-amber"}">YouTube OAuth: ${sys.credentials.youtube_oauth ? "Token Found" : "Missing"}</span>`,
        `<span class="badge ${sys.credentials.instagram_api ? "badge-green" : ""}">Instagram Graph: ${sys.credentials.instagram_api ? "Configured" : "Optional / Off"}</span>`,
      ].join("");
    }
  } catch (err) {
    console.warn("Telemetry error:", err);
  }
}

/* ---------------- Category Cards & Options ---------------- */
function setCategory(cat, fromUser = false) {
  state.category = cat;
  if (fromUser) state.categoryLockedByUser = true;
  document.querySelectorAll(".cat-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.cat === cat);
  });
}

function readPipelineOptions() {
  const maxVal = $("opt-max-clips").value;
  return {
    url: $("input-url").value.trim(),
    category: state.category,
    max_clips: maxVal ? Number(maxVal) : null,
    enable_multimodal: $("opt-multimodal").checked,
    use_cache: $("opt-cache").checked,
    enable_jump_cuts: $("opt-jump-cuts").checked,
    enable_sfx: $("opt-sfx").checked,
    enable_flash_hook: $("opt-flash-hook").checked,
    whisper_model: $("opt-whisper").value,
  };
}

/* ---------------- Stream Banner & Heatmap ---------------- */
function renderStreamBanner() {
  const banner = $("stream-banner");
  if (!state.info || !state.info.title) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  $("stream-title").textContent = state.info.title;
  const dur = Number(state.info.duration) || 0;
  $("stream-sub").textContent = `${state.info.channel || "Creator"} · Duration ${formatDuration(dur)} (${dur}s) · Target Quota: ${state.candidates.length} clips`;

  const svg = $("heatmap-svg");
  const W = 600;
  const H = 44;
  let parts = [];

  const heat = state.info.heatmap || [];
  if (heat.length > 1) {
    const pts = heat.map((pt, i) => {
      const x = ((pt.start_time || (i / heat.length) * dur) / Math.max(1, dur)) * W;
      const y = H - Math.max(2, (Number(pt.value) || 0) * (H - 8)) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    parts.push(`<polyline fill="none" stroke="#38bdf8" stroke-width="1.6" opacity="0.7" points="${pts.join(" ")}" />`);
  } else {
    parts.push(`<line x1="0" y1="${H - 6}" x2="${W}" y2="${H - 6}" stroke="#232c42" stroke-width="1.5" />`);
  }

  state.candidates.forEach((c, idx) => {
    const sec = tsToSeconds(c.start_time);
    const x = dur > 0 ? Math.max(4, Math.min(W - 4, (sec / dur) * W)) : ((idx + 1) / (state.candidates.length + 1)) * W;
    const hVal = Math.max(10, Math.round(((c.viral_score || 70) / 100) * (H - 8)));
    parts.push(
      `<rect class="hm-marker" data-idx="${idx}" x="${(x - 3).toFixed(1)}" y="${H - hVal}" width="6" height="${hVal}" rx="2" fill="#818cf8" opacity="0.9" style="cursor:pointer"><title>#${idx + 1} (${c.viral_score}/100) ${escapeHtml(c.start_time)}</title></rect>`
    );
  });

  svg.innerHTML = parts.join("");
  svg.querySelectorAll(".hm-marker").forEach((el) => {
    el.addEventListener("click", () => {
      const card = document.querySelector(`.cand-card[data-idx="${el.dataset.idx}"]`);
      if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  });
}

/* ---------------- Candidate Cards ---------------- */
function updateSelectedCount() {
  $("selected-count").textContent = String(state.selectedIndices.size);
  $("btn-render-selected").disabled = state.selectedIndices.size === 0 || state.jobStatus === "running";
}

function renderCandidatesList() {
  const listEl = $("candidates-list");
  $("cand-count-badge").textContent = `${state.candidates.length} clips`;
  const resumeBtn = $("btn-resume-batch");
  if (state.lastBatchId) {
    resumeBtn.classList.remove("hidden");
  } else {
    resumeBtn.classList.add("hidden");
  }

  if (!state.candidates.length) {
    listEl.innerHTML = `
      <div class="empty-state">
        <p>Paste a YouTube link above and click <strong>1. Analyze &amp; Hunt Clips</strong> to discover viral moments, preview 360p clips, and edit hooks before rendering.</p>
      </div>`;
    updateSelectedCount();
    return;
  }

  listEl.innerHTML = state.candidates
    .map((c, idx) => {
      const checked = state.selectedIndices.has(idx);
      const r = c.rubric || {};
      const dur = Math.max(0, Math.round(tsToSeconds(c.end_time) - tsToSeconds(c.start_time)));
      return `
        <div class="cand-card ${checked ? "checked" : ""}" data-idx="${idx}">
          <div class="cand-top">
            <input type="checkbox" class="cand-check" data-idx="${idx}" ${checked ? "checked" : ""} />
            <span class="badge">#${String(idx + 1).padStart(2, "0")}</span>
            <span class="score-pill">${escapeHtml(c.viral_score)}/100</span>
            <span class="badge ${c.multimodal_verified ? "badge-green" : "badge-amber"}">
              ${c.multimodal_verified ? "MM Video+Audio Verified" : "Transcript Only"}
            </span>
            <span class="badge badge-accent">${escapeHtml(c.hook_archetype || "Viral Hook")}</span>
            <span class="badge" style="margin-left:auto">${dur}s raw</span>
          </div>

          <div class="cand-fields">
            <label>Hook Banner (Top Divider)
              <input type="text" class="hook-input" data-field="hook_banner" data-idx="${idx}" value="${escapeHtml(c.hook_banner || "")}" />
            </label>
            <label>Short Title
              <input type="text" data-field="title" data-idx="${idx}" value="${escapeHtml(c.title || "")}" />
            </label>
            <label>Start
              <input type="text" data-field="start_time" data-idx="${idx}" value="${escapeHtml(c.start_time || "")}" />
            </label>
            <label>End
              <input type="text" data-field="end_time" data-idx="${idx}" value="${escapeHtml(c.end_time || "")}" />
            </label>
          </div>

          <div class="rubric-row">
            <span class="rubric-chip">Hook ${r.hook ?? "-"}/30</span>
            <span class="rubric-chip">Energy ${r.energy ?? "-"}/25</span>
            <span class="rubric-chip">Standalone ${r.standalone ?? "-"}/20</span>
            <span class="rubric-chip">Payoff ${r.payoff ?? "-"}/15</span>
            <span class="rubric-chip">Visual ${r.visual ?? "-"}/10</span>
          </div>

          <div class="cand-bottom">
            <p class="cand-reason">${escapeHtml(c.reason || "")}</p>
            <div style="display:flex;gap:6px;align-items:center;flex-shrink:0">
              <select class="mini-select cand-layout-sel" data-idx="${idx}" title="Framing Mode Override">
                <option value="auto" ${(c.layout_override || "auto") === "auto" ? "selected" : ""}>Auto Framing</option>
                <option value="split_facecam" ${c.layout_override === "split_facecam" ? "selected" : ""}>Split Facecam</option>
                <option value="fullcam" ${c.layout_override === "fullcam" ? "selected" : ""}>Full-Screen Cam</option>
                <option value="gameplay_only" ${c.layout_override === "gameplay_only" ? "selected" : ""}>Gameplay Focus</option>
              </select>
              <button class="btn btn-secondary btn-xs btn-preview-360" data-idx="${idx}">▶ Preview 360p</button>
            </div>
          </div>
          <div class="cand-preview-box hidden" id="preview-box-${idx}"></div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll(".cand-check").forEach((cb) => {
    cb.addEventListener("change", (e) => {
      const i = Number(e.target.dataset.idx);
      if (e.target.checked) state.selectedIndices.add(i);
      else state.selectedIndices.delete(i);
      e.target.closest(".cand-card").classList.toggle("checked", e.target.checked);
      updateSelectedCount();
    });
  });

  listEl.querySelectorAll("input[data-field]").forEach((inp) => {
    inp.addEventListener("input", (e) => {
      const i = Number(e.target.dataset.idx);
      const field = e.target.dataset.field;
      if (state.candidates[i]) state.candidates[i][field] = e.target.value;
    });
  });

  listEl.querySelectorAll(".cand-layout-sel").forEach((sel) => {
    sel.addEventListener("change", (e) => {
      const i = Number(e.target.dataset.idx);
      if (state.candidates[i]) state.candidates[i].layout_override = e.target.value;
    });
  });

  listEl.querySelectorAll(".btn-preview-360").forEach((btn) => {
    btn.addEventListener("click", () => toggleCandidatePreview(Number(btn.dataset.idx), btn));
  });

  updateSelectedCount();
}

async function toggleCandidatePreview(idx, btn) {
  const box = $(`preview-box-${idx}`);
  if (!box) return;
  if (!box.classList.contains("hidden")) {
    box.classList.add("hidden");
    box.innerHTML = "";
    btn.textContent = "▶ Preview 360p";
    return;
  }

  const cand = state.candidates[idx];
  const url = $("input-url").value.trim();
  btn.disabled = true;
  btn.textContent = "Loading 360p...";
  try {
    let previewUrl = cand.preview_file ? `/api/previews/${encodeURIComponent(cand.preview_file)}` : null;
    if (!previewUrl) {
      const resp = await api("/api/previews/ensure", {
        method: "POST",
        body: JSON.stringify({ url, start_time: cand.start_time, end_time: cand.end_time }),
      });
      previewUrl = resp.preview_url;
    }
    box.innerHTML = `<video controls autoplay playsinline src="${previewUrl}"></video>`;
    box.classList.remove("hidden");
    btn.textContent = "Hide Preview";
  } catch (err) {
    toast(`Preview failed: ${err.message}`, true);
    btn.textContent = "▶ Preview 360p";
  } finally {
    btn.disabled = false;
  }
}

/* ---------------- Job Polling & Live Logs ---------------- */
function updateStepper(stage, status) {
  const order = ["ingest", "analyze", "render", "complete"];
  const curIdx = order.indexOf(stage);
  document.querySelectorAll("#pipeline-stepper .step").forEach((el) => {
    const idx = order.indexOf(el.dataset.step);
    el.classList.remove("active", "done");
    if (status === "done" || (curIdx >= 0 && idx < curIdx)) el.classList.add("done");
    else if (status === "running" && idx === curIdx) el.classList.add("active");
  });
}

function setControlsBusy(busy) {
  $("btn-analyze").disabled = busy;
  $("btn-auto-batch").disabled = busy;
  $("btn-resume-batch").disabled = busy;
  $("btn-render-selected").disabled = busy || state.selectedIndices.size === 0;
  $("btn-stop-job").classList.toggle("hidden", !busy);
}

async function pollJob(forceFull = false, initialSync = false) {
  try {
    const since = forceFull ? 0 : state.logSeq;
    const data = await api(`/api/jobs/current?since_seq=${since}`);
    const job = data.job;
    const prevStatus = state.jobStatus;
    state.jobStatus = job.status;

    $("job-dot").className = `status-dot ${job.status}`;
    $("job-header-text").textContent = job.status === "running"
      ? `${job.message} (${job.progress_pct}%)`
      : `${job.status.toUpperCase()} · ${job.message}`;
    $("console-pct").textContent = `${job.progress_pct}%`;
    $("job-progress-bar").style.width = `${job.progress_pct}%`;
    $("job-progress-sub").textContent = job.rank > 0 ? `Clip ${job.rank}/${job.total} · ${job.message}` : job.message;
    updateStepper(job.stage, job.status);
    setControlsBusy(job.status === "running");

    const logEl = $("log-console");
    if (forceFull && job.logs.length) {
      logEl.textContent = job.logs.join("\n");
      logEl.scrollTop = logEl.scrollHeight;
    } else if (job.logs.length && job.log_seq > state.logSeq) {
      const prefix = logEl.textContent === "Ready. Conda env: train_detection" ? "" : `${logEl.textContent}\n`;
      logEl.textContent = prefix + job.logs.join("\n");
      logEl.scrollTop = logEl.scrollHeight;
    }
    state.logSeq = job.log_seq;

    // Sync session only on initial page load or when a running job transitions
    if (data.session && (initialSync || prevStatus === "running")) {
      const ses = data.session;
      state.lastSessionUrl = ses.url || "";
      if (initialSync && ses.url && !$("input-url").value) $("input-url").value = ses.url;
      if (initialSync && ses.category && !state.categoryLockedByUser) setCategory(ses.category, false);
      if (ses.last_batch_id !== undefined) state.lastBatchId = ses.last_batch_id;
      if (ses.info !== undefined) {
        state.info = ses.info;
        renderStreamBanner();
      }
      if (Array.isArray(ses.candidates) && (initialSync || job.mode === "analyze" || job.mode === "auto_batch")) {
        state.candidates = ses.candidates;
        state.selectedIndices = new Set(ses.candidates.map((_, i) => i));
        renderStreamBanner();
        renderCandidatesList();
      }
    }

    if (prevStatus === "running" && job.status !== "running") {
      loadTelemetry();
      loadBatches();
      if (job.status === "done") toast(job.message || "Pipeline task finished!");
      if (job.status === "error") toast(`Job error: ${job.error}`, true);
    }

    scheduleNextPoll(job.status === "running" ? 850 : 4500);
  } catch (err) {
    scheduleNextPoll(5000);
  }
}

function scheduleNextPoll(ms) {
  if (state.pollTimer) clearTimeout(state.pollTimer);
  state.pollTimer = setTimeout(() => pollJob(false), ms);
}

function _clearStaleSessionUi(newUrl) {
  if (newUrl && newUrl !== state.lastSessionUrl) {
    state.info = null;
    state.candidates = [];
    state.selectedIndices.clear();
    state.lastBatchId = null;
    renderStreamBanner();
    renderCandidatesList();
  }
}

/* ---------------- Actions (Analyze / Render / Stop / Resume) ---------------- */
async function startAnalyze() {
  const opts = readPipelineOptions();
  if (!opts.url) return toast("Please enter a YouTube URL first.", true);
  state.categoryLockedByUser = true;
  _clearStaleSessionUi(opts.url);
  try {
    $("log-console").textContent = "";
    state.logSeq = 0;
    await api("/api/jobs/analyze", {
      method: "POST",
      body: JSON.stringify({
        url: opts.url,
        category: opts.category,
        max_clips: opts.max_clips,
        enable_multimodal: opts.enable_multimodal,
        use_cache: opts.use_cache,
      }),
    });
    pollJob(false, false);
  } catch (err) {
    toast(err.message, true);
  }
}

async function startRenderSelected(resumeDir = null) {
  const opts = readPipelineOptions();
  const picked = state.candidates.filter((_, i) => state.selectedIndices.has(i));
  if (!picked.length) return toast("Select at least one clip to render.", true);
  state.categoryLockedByUser = true;
  try {
    $("log-console").textContent = "";
    state.logSeq = 0;
    await api("/api/jobs/render", {
      method: "POST",
      body: JSON.stringify({
        url: opts.url,
        category: opts.category,
        info: state.info || {},
        clips: picked,
        enable_jump_cuts: opts.enable_jump_cuts,
        enable_sfx: opts.enable_sfx,
        enable_flash_hook: opts.enable_flash_hook,
        whisper_model: opts.whisper_model,
        resume_dir: resumeDir,
      }),
    });
    pollJob(false, false);
  } catch (err) {
    toast(err.message, true);
  }
}

async function startAutoBatch() {
  const opts = readPipelineOptions();
  if (!opts.url) return toast("Please enter a YouTube URL first.", true);
  state.categoryLockedByUser = true;
  _clearStaleSessionUi(opts.url);
  try {
    $("log-console").textContent = "";
    state.logSeq = 0;
    await api("/api/jobs/auto-batch", {
      method: "POST",
      body: JSON.stringify(opts),
    });
    pollJob(false, false);
  } catch (err) {
    toast(err.message, true);
  }
}

/* ---------------- Shorts Library Tab ---------------- */
async function loadBatches() {
  try {
    const data = await api("/api/batches");
    state.batches = data.batches || [];
    const totalClips = state.batches.reduce((acc, b) => acc + (b.clip_count || 0), 0);
    $("nav-library-count").textContent = String(totalClips);

    const sel = $("batch-select");
    if (!state.batches.length) {
      sel.innerHTML = `<option value="">No batches yet</option>`;
      $("lib-clips-list").innerHTML = `<div class="empty-state">No Shorts rendered yet.</div>`;
      return;
    }

    const preferred = state.activeBatchId && state.batches.some((b) => b.id === state.activeBatchId)
      ? state.activeBatchId
      : state.batches[0].id;
    sel.innerHTML = state.batches
      .map((b) => `<option value="${escapeHtml(b.id)}">${escapeHtml(b.title)} (${b.clip_count} clips · ${b.size_mb} MB)</option>`)
      .join("");
    sel.value = preferred;
    await selectBatch(preferred);
  } catch (err) {
    toast(`Failed to load batches: ${err.message}`, true);
  }
}

async function selectBatch(batchId) {
  state.activeBatchId = batchId;
  const batchMeta = state.batches.find((b) => b.id === batchId);
  $("batch-stats-text").textContent = batchMeta ? `${batchMeta.clip_count} clips · ${batchMeta.size_mb} MB` : "";
  try {
    const data = await api(`/api/batches/${encodeURIComponent(batchId)}`);
    state.activeBatchClips = data.clips || [];
    renderLibraryClips();
    if (state.activeBatchClips.length) {
      const keep = state.activeClip && state.activeBatchClips.find((c) => c.filename === state.activeClip.filename);
      selectLibraryClip(keep || state.activeBatchClips[0]);
    } else {
      state.activeClip = null;
      $("shorts-player").removeAttribute("src");
      $("lib-inspector").innerHTML = `<div class="empty-state">Batch folder is empty.</div>`;
    }
  } catch (err) {
    toast(err.message, true);
  }
}

function renderLibraryClips() {
  const listEl = $("lib-clips-list");
  listEl.innerHTML = state.activeBatchClips
    .map((c) => {
      const active = state.activeClip && state.activeClip.filename === c.filename;
      return `
        <button class="lib-clip-item ${active ? "active" : ""}" data-fn="${escapeHtml(c.filename)}">
          <div class="lib-clip-item-top">
            <span class="badge">#${String(c.rank).padStart(2, "0")}</span>
            ${c.viral_score ? `<span class="badge badge-green">${c.viral_score}/100</span>` : ""}
            <span class="muted-text" style="margin-left:auto">${c.size_mb} MB</span>
          </div>
          <div class="lib-clip-title">${escapeHtml(c.title)}</div>
          <div class="lib-clip-meta">${c.duration_sec || "?"}s · ${c.fps}fps · ${c.jump_cuts} cuts</div>
        </button>
      `;
    })
    .join("");

  listEl.querySelectorAll(".lib-clip-item").forEach((el) => {
    el.addEventListener("click", () => {
      const found = state.activeBatchClips.find((c) => c.filename === el.dataset.fn);
      if (found) selectLibraryClip(found);
    });
  });
}

function selectLibraryClip(clip) {
  state.activeClip = clip;
  renderLibraryClips();

  const video = $("shorts-player");
  video.src = `${clip.media_url}?t=${Date.now()}`;
  video.playbackRate = Number($("player-speed").value || "1");
  $("player-badge").textContent = `#${String(clip.rank).padStart(2, "0")} · ${clip.fps}fps ${clip.encoder}`;

  const r = clip.rubric || {};
  const inspector = $("lib-inspector");
  inspector.innerHTML = `
    <div class="inspector-section">
      <h3>Quick Social Copy</h3>
      <div class="copy-bar">
        <button class="btn btn-secondary btn-xs" id="btn-copy-title">Copy Title</button>
        <button class="btn btn-secondary btn-xs" id="btn-copy-desc">Copy Caption + Hashtags</button>
        <button class="btn btn-secondary btn-xs" id="btn-copy-tags">Copy Hashtags</button>
      </div>
    </div>

    <div class="inspector-section">
      <h3>Render Technical Specs</h3>
      <div class="spec-grid">
        <div class="spec-box"><span>Duration</span><strong>${clip.duration_sec}s</strong></div>
        <div class="spec-box"><span>Format</span><strong>${clip.fps}fps ${escapeHtml(clip.encoder)}</strong></div>
        <div class="spec-box"><span>Scene Mode</span><strong>${escapeHtml(clip.scene_mode || clip.category)}</strong></div>
        <div class="spec-box"><span>Jump Cuts</span><strong>${clip.jump_cuts} segs</strong></div>
        <div class="spec-box"><span>Audio Peaks</span><strong>${(clip.audio_peaks || []).length} pops</strong></div>
        <div class="spec-box"><span>Flash Hook</span><strong>${clip.flash_hook_sec || 0}s</strong></div>
      </div>
      ${clip.viral_score ? `
      <div class="rubric-row" style="margin-top:8px">
        <span class="rubric-chip">Hook ${r.hook ?? "-"}/30</span>
        <span class="rubric-chip">Energy ${r.energy ?? "-"}/25</span>
        <span class="rubric-chip">Standalone ${r.standalone ?? "-"}/20</span>
        <span class="rubric-chip">Payoff ${r.payoff ?? "-"}/15</span>
        <span class="rubric-chip">Visual ${r.visual ?? "-"}/10</span>
      </div>` : ""}
      ${clip.reason ? `<p class="muted-text" style="margin-top:6px">${escapeHtml(clip.reason)}</p>` : ""}
    </div>

    <div class="inspector-section">
      <h3>Edit Metadata &amp; Re-Render</h3>
      <div class="meta-edit-form">
        <label>YouTube Title
          <input type="text" id="ed-title" value="${escapeHtml(clip.title)}" />
        </label>
        <label>Hook Banner (0–2.5s overlay)
          <input type="text" id="ed-hook" value="${escapeHtml(clip.hook_banner || "")}" />
        </label>
        <label>Caption / Pinned Comment Question
          <textarea id="ed-caption" rows="2">${escapeHtml(clip.caption || "")}</textarea>
        </label>
        <label>Hashtags (space separated)
          <input type="text" id="ed-tags" value="${escapeHtml((clip.hashtags || []).join(" "))}" />
        </label>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px">
          <label>Start Time
            <input type="text" id="ed-start" value="${escapeHtml(clip.start_time || "")}" />
          </label>
          <label>End Time
            <input type="text" id="ed-end" value="${escapeHtml(clip.end_time || "")}" />
          </label>
          <label>Framing Override
            <select id="ed-layout-override">
              <option value="auto" ${(clip.layout_override || "auto") === "auto" ? "selected" : ""}>Auto (AI Scene)</option>
              <option value="split_facecam" ${clip.layout_override === "split_facecam" ? "selected" : ""}>Split Facecam</option>
              <option value="fullcam" ${clip.layout_override === "fullcam" ? "selected" : ""}>Full-Screen Cam</option>
              <option value="gameplay_only" ${clip.layout_override === "gameplay_only" ? "selected" : ""}>Gameplay Focus</option>
            </select>
          </label>
        </div>
        <div class="rerender-opts">
          <label class="toggle-chip compact"><input type="checkbox" id="ed-flash" ${clip.flash_hook_sec > 0 ? "checked" : ""}/><span>0.9s Flash Hook</span></label>
          <label class="toggle-chip compact"><input type="checkbox" id="ed-cuts" checked/><span>Jump Cuts</span></label>
          <label class="toggle-chip compact"><input type="checkbox" id="ed-sfx" checked/><span>SFX</span></label>
        </div>
        <div class="btn-row" style="margin-top:4px">
          <button class="btn btn-primary btn-sm" id="btn-save-meta">Save Metadata</button>
          <button class="btn btn-secondary btn-sm" id="btn-rerender-clip" ${clip.source_url ? "" : "disabled"}>🔄 Re-render Clip</button>
          <button class="btn btn-danger btn-sm" id="btn-delete-clip" style="margin-left:auto">Delete</button>
        </div>
      </div>
    </div>
  `;

  $("btn-copy-title").onclick = () => copyText($("ed-title").value, "Title copied!");
  $("btn-copy-desc").onclick = () => copyText(`${$("ed-caption").value}\n\n${$("ed-tags").value}`.trim(), "Caption + hashtags copied!");
  $("btn-copy-tags").onclick = () => copyText($("ed-tags").value, "Hashtags copied!");

  $("btn-save-meta").onclick = async () => {
    try {
      await api("/api/clips/meta", {
        method: "POST",
        body: JSON.stringify({
          batch_id: clip.batch_id,
          filename: clip.filename,
          title: $("ed-title").value,
          hook_banner: $("ed-hook").value,
          caption: $("ed-caption").value,
          hashtags: $("ed-tags").value.split(/\s+/).filter(Boolean),
        }),
      });
      toast("Metadata saved!");
      await selectBatch(clip.batch_id);
    } catch (err) {
      toast(err.message, true);
    }
  };

  $("btn-rerender-clip").onclick = async () => {
    try {
      await api("/api/clips/rerender", {
        method: "POST",
        body: JSON.stringify({
          batch_id: clip.batch_id,
          filename: clip.filename,
          category: clip.category || state.category,
          layout_override: $("ed-layout-override").value,
          start_time: $("ed-start").value,
          end_time: $("ed-end").value,
          title: $("ed-title").value,
          hook_banner: $("ed-hook").value,
          caption: $("ed-caption").value,
          hashtags: $("ed-tags").value.split(/\s+/).filter(Boolean),
          enable_flash_hook: $("ed-flash").checked,
          enable_jump_cuts: $("ed-cuts").checked,
          enable_sfx: $("ed-sfx").checked,
        }),
      });
      toast("Re-rendering clip in background...");
      switchTab("studio");
      pollJob(true);
    } catch (err) {
      toast(err.message, true);
    }
  };

  $("btn-delete-clip").onclick = async () => {
    if (!confirm(`Delete ${clip.filename}?`)) return;
    try {
      await api("/api/clips/delete", {
        method: "POST",
        body: JSON.stringify({ batch_id: clip.batch_id, filename: clip.filename }),
      });
      toast("Clip deleted.");
      state.activeClip = null;
      await loadBatches();
    } catch (err) {
      toast(err.message, true);
    }
  };
}

async function copyText(txt, okMsg) {
  try {
    await navigator.clipboard.writeText(txt);
    toast(okMsg);
  } catch {
    toast("Clipboard copy blocked.", true);
  }
}

/* ---------------- Settings & Azure Tab ---------------- */
async function loadSettingsTab() {
  try {
    const [envData, qData] = await Promise.all([api("/api/env"), api("/api/azure/queue")]);
    const formEl = $("env-form");
    formEl.innerHTML = Object.entries(envData.env)
      .map(([k, info]) => {
        const isSecret = k === "GEMINI_API_KEY" || k === "IG_ACCESS_TOKEN";
        return `
          <div class="env-row">
            <label><span>${escapeHtml(k)}</span><span class="badge ${info.is_set ? "badge-green" : ""}">${info.is_set ? "Set" : "Unset"}</span></label>
            <input type="${isSecret ? "password" : "text"}" data-env-key="${escapeHtml(k)}" value="${escapeHtml(info.display || "")}" placeholder="${isSecret ? "Enter new value to update" : "Not configured"}" />
          </div>
        `;
      })
      .join("");

    const qEl = $("azure-queue-list");
    if (!qData.items.length) {
      qEl.innerHTML = `<p class="muted-text">No ready (.mp4 + .json) pairs in output/.</p>`;
    } else {
      qEl.innerHTML = qData.items
        .map((it) => `
          <div class="queue-item">
            <div style="display:flex;justify-content:space-between">
              <strong>${escapeHtml(it.filename)}</strong>
              <span class="badge">${it.size_mb} MB</span>
            </div>
            <pre>${escapeHtml(JSON.stringify(it.youtube_payload.snippet, null, 2))}</pre>
          </div>
        `)
        .join("");
    }
    loadTelemetry();
  } catch (err) {
    toast(err.message, true);
  }
}

async function saveEnvForm() {
  const values = {};
  document.querySelectorAll("input[data-env-key]").forEach((inp) => {
    values[inp.dataset.envKey] = inp.value;
  });
  try {
    await api("/api/env", { method: "POST", body: JSON.stringify({ values }) });
    toast(".env configuration updated cleanly!");
    loadSettingsTab();
  } catch (err) {
    toast(err.message, true);
  }
}

async function runAzureSync(dryRun) {
  const con = $("azure-console");
  con.textContent = dryRun ? "Running dry-run preview..." : "Syncing clips to Azure VM...";
  try {
    const res = await api("/api/azure/sync", {
      method: "POST",
      body: JSON.stringify({ dry_run: dryRun }),
    });
    if (res.ok) {
      con.textContent = res.output || `Success (${res.count} clip(s))`;
      toast(dryRun ? "Dry-run preview ready" : `Synced ${res.count} clip(s)!`);
    } else {
      con.textContent = `${res.output || ""}\n[Error] ${res.error}`;
      toast(res.error, true);
    }
  } catch (err) {
    con.textContent = `[Error] ${err.message}`;
    toast(err.message, true);
  }
}

/* ---------------- Wire Up Events ---------------- */
window.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".cat-card").forEach((card) => {
    card.addEventListener("click", () => setCategory(card.dataset.cat, true));
  });

  $("btn-analyze").addEventListener("click", startAnalyze);
  $("btn-auto-batch").addEventListener("click", startAutoBatch);
  $("btn-render-selected").addEventListener("click", () => startRenderSelected(null));
  $("btn-resume-batch").addEventListener("click", () => {
    if (state.lastBatchId) startRenderSelected(`output/${state.lastBatchId}`);
  });
  $("btn-stop-job").addEventListener("click", async () => {
    await api("/api/jobs/cancel", { method: "POST" });
    toast("Stopping job after active step...");
  });

  $("btn-sel-all").addEventListener("click", () => {
    state.selectedIndices = new Set(state.candidates.map((_, i) => i));
    renderCandidatesList();
  });
  $("btn-sel-top5").addEventListener("click", () => {
    state.selectedIndices = new Set(state.candidates.slice(0, 5).map((_, i) => i));
    renderCandidatesList();
  });
  $("btn-sel-none").addEventListener("click", () => {
    state.selectedIndices.clear();
    renderCandidatesList();
  });

  $("batch-select").addEventListener("change", (e) => selectBatch(e.target.value));
  $("btn-refresh-library").addEventListener("click", loadBatches);
  $("btn-open-batch-folder").addEventListener("click", () => {
    if (state.activeBatchId) api(`/api/open-folder?batch_id=${encodeURIComponent(state.activeBatchId)}`, { method: "POST" });
  });
  $("btn-open-output-root").addEventListener("click", () => {
    api("/api/open-folder", { method: "POST" });
  });

  $("opt-safezone").addEventListener("change", (e) => {
    $("safezone-overlay").classList.toggle("hidden", !e.target.checked);
  });
  $("player-speed").addEventListener("change", (e) => {
    $("shorts-player").playbackRate = Number(e.target.value);
  });

  $("btn-save-env").addEventListener("click", saveEnvForm);
  $("btn-azure-dryrun").addEventListener("click", () => runAzureSync(true));
  $("btn-azure-sync").addEventListener("click", () => runAzureSync(false));
  $("btn-clear-cache").addEventListener("click", async () => {
    const res = await api("/api/cache/clear", { method: "POST" });
    toast(`Cleared ${res.removed_files} cached file(s)!`);
    loadTelemetry();
  });

  loadTelemetry();
  loadBatches();
  pollJob(true, true);
  const initialTab = new URLSearchParams(window.location.search).get("tab");
  if (initialTab && ["studio", "library", "settings"].includes(initialTab)) {
    switchTab(initialTab);
  }
});
