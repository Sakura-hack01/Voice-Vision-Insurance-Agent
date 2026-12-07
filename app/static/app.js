/* RISD Library Contents Claim Studio — Dual-Mode (Browser Standalone Engine + FastAPI/Ollama Backend) */

const IS_STATIC_PAGES = window.location.hostname?.endsWith("github.io") || window.location.protocol === "file:";
const SAVED_BACKEND = typeof localStorage !== "undefined" ? localStorage.getItem("claim_backend_url") : null;
let API_ORIGIN = IS_STATIC_PAGES ? (SAVED_BACKEND || "http://127.0.0.1:4177") : window.location.origin;
let WS_ORIGIN = API_ORIGIN.replace(/^http/, "ws");

const LIVE_FRAME_WIDTH = 768;
const HIRES_FRAME_WIDTH = 1600;
const LIVE_INTERVAL_MS = 1000;
const HIRES_INTERVAL_MS = 2800;

const CURRENCY_SYM = { USD: "$", GBP: "£", INR: "₹", CAD: "C$", AUD: "A$", EUR: "€" };

const els = {
  localeSelect: document.querySelector("#localeSelect"),
  sweepTimer: document.querySelector("#sweepTimer"),
  scalePill: document.querySelector("#scalePill"),
  connStatus: document.querySelector("#connStatus"),
  frameCountLabel: document.querySelector("#frameCountLabel"),
  cameraPreview: document.querySelector("#cameraPreview"),
  cameraPlaceholder: document.querySelector("#cameraPlaceholder"),
  hudFocus: document.querySelector("#hudFocus"),
  hudPan: document.querySelector("#hudPan"),
  hudGlare: document.querySelector("#hudGlare"),
  hudImu: document.querySelector("#hudImu"),
  cvHintBar: document.querySelector("#cvHintBar"),
  micBtn: document.querySelector("#micBtn"),
  camBtn: document.querySelector("#camBtn"),
  snapBtn: document.querySelector("#snapBtn"),
  uploadBtn: document.querySelector("#uploadBtn"),
  mediaUploadInput: document.querySelector("#mediaUploadInput"),
  newSweepBtn: document.querySelector("#newSweepBtn"),
  demoSweepBtn: document.querySelector("#demoSweepBtn"),
  finalizeBtn: document.querySelector("#finalizeBtn"),
  exportJsonBtn: document.querySelector("#exportJsonBtn"),
  exportZipLink: document.querySelector("#exportZipLink"),
  exportHtmlLink: document.querySelector("#exportHtmlLink"),
  agentFeed: document.querySelector("#agentFeed"),
  booksTbody: document.querySelector("#booksTbody"),
  itemsTbody: document.querySelector("#itemsTbody"),
  tabBookCount: document.querySelector("#tabBookCount"),
  tabItemCount: document.querySelector("#tabItemCount"),
  transcriptBox: document.querySelector("#transcriptBox"),
  textForm: document.querySelector("#textForm"),
  textInput: document.querySelector("#textInput"),
  reviewBox: document.querySelector("#reviewBox"),
  rqCount: document.querySelector("#rqCount"),
  liveCanvas: document.querySelector("#liveCanvas"),
  hiResCanvas: document.querySelector("#hiResCanvas"),
  shelfWidthInput: document.querySelector("#shelfWidthInput"),
  applyWidthBtn: document.querySelector("#applyWidthBtn"),
  confirmPrintBtn: document.querySelector("#confirmPrintBtn"),
  markFirstEdBtn: document.querySelector("#markFirstEdBtn"),
  arucoBtn: document.querySelector("#arucoBtn"),
  backendBtn: document.querySelector("#backendBtn"),
  arucoDialog: document.querySelector("#arucoDialog"),
  closeArucoBtn: document.querySelector("#closeArucoBtn"),
  frameDialog: document.querySelector("#frameDialog"),
  frameModalTitle: document.querySelector("#frameModalTitle"),
  frameModalImg: document.querySelector("#frameModalImg"),
  closeFrameBtn: document.querySelector("#closeFrameBtn"),
  engineDialog: document.querySelector("#engineDialog"),
  closeEngineBtn: document.querySelector("#closeEngineBtn"),
  engineModeSelect: document.querySelector("#engineModeSelect"),
  backendUrlInput: document.querySelector("#backendUrlInput"),
  ollamaUrlInput: document.querySelector("#ollamaUrlInput"),
  visionModelInput: document.querySelector("#visionModelInput"),
  byoApiKeyInput: document.querySelector("#byoApiKeyInput"),
  gbKeyInput: document.querySelector("#gbKeyInput"),
  saveEngineBtn: document.querySelector("#saveEngineBtn"),
  multiCountryTbody: document.querySelector("#multiCountryTbody"),
  gtFileInput: document.querySelector("#gtFileInput"),
  scoreDemoGtBtn: document.querySelector("#scoreDemoGtBtn"),
  passBarResults: document.querySelector("#passBarResults"),
};

function E() {
  if (typeof RISDBrowserEngine !== "undefined") return RISDBrowserEngine;
  if (typeof window !== "undefined" && window.RISDBrowserEngine) return window.RISDBrowserEngine;
  return null;
}

let engineConfig = {
  mode: (typeof localStorage !== "undefined" && localStorage.getItem("claim_engine_mode")) || (IS_STATIC_PAGES && !SAVED_BACKEND ? "browser" : "backend"),
  ollamaUrl: (typeof localStorage !== "undefined" && localStorage.getItem("claim_ollama_url")) || "http://127.0.0.1:11434",
  visionModel: (typeof localStorage !== "undefined" && localStorage.getItem("claim_vision_model")) || "qwen2.5vl:7b",
  apiKey: (typeof sessionStorage !== "undefined" && sessionStorage.getItem("claim_byo_api_key")) || "",
  googleBooksKey: (typeof sessionStorage !== "undefined" && sessionStorage.getItem("claim_gb_key")) || "",
};

let sessionId = null;
let ownerToken = null;
let state = null;
let liveSocket = null;
let connectionPromise = null;
let generation = 0;
let audioContext = null;
let audioStream = null;
let inputSource = null;
let inputProcessor = null;
let isMicOn = false;
let cameraStream = null;
let liveFrameTimer = null;
let hiResFrameTimer = null;
let sweepTimerInterval = null;
let sweepStartMs = null;
let nextPlaybackTime = 0;
let imuYaw = null;
let imuPitch = null;
let serverSttBackend = "live";
let speechRec = null;
const playbackSources = new Set();

// Browser-Standalone runtime buffers
let browserFrames = {}; // { "frames/frame_0001_t004s.jpg": "data:image/jpeg;base64,..." }
let browserFrameIdx = 0;
let browserWallObs = [];
let browserStatedWidthCm = null;
let browserScaleInfo = null;
let prevLumaGrid = null;
let lastParsedLuma = null;
let prevLiveTs = 0;
let lastSpokenHintMs = 0;
let isBrowserProcessing = false;
let isDemoWalkthrough = false;

function isBackendMode() {
  return engineConfig.mode === "backend";
}

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function sym(cur) {
  return CURRENCY_SYM[cur] || `${cur || "$"} `;
}

function setConnStatus(text, tone = "") {
  els.connStatus.textContent = text;
  els.connStatus.className = `mono-chip ${tone}`.trim();
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (ownerToken) headers["X-Sweep-Owner"] = ownerToken;
  let controller = null;
  let timer = null;
  if (options.timeoutMs && typeof AbortController !== "undefined") {
    controller = new AbortController();
    timer = setTimeout(() => controller.abort(), options.timeoutMs);
  }
  try {
    const res = await fetch(`${API_ORIGIN}${path}`, {
      credentials: "include",
      ...options,
      signal: controller ? controller.signal : options.signal,
      headers,
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
    return payload;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function stopPlayback() {
  for (const src of playbackSources) {
    try { src.stop(); } catch (_) {}
  }
  playbackSources.clear();
  nextPlaybackTime = audioContext?.currentTime || 0;
  try { window.speechSynthesis?.cancel(); } catch (_) {}
}

function speakTextFallback(text) {
  if (!text || typeof window === "undefined" || !window.speechSynthesis) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.03;
    window.speechSynthesis.speak(u);
  } catch (_) {}
}

function playPcm24(b64) {
  audioContext = audioContext || new AudioContext();
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer);
  const buf = audioContext.createBuffer(1, pcm.length, 24000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = audioContext.createBufferSource();
  src.buffer = buf;
  src.connect(audioContext.destination);
  const startAt = Math.max(audioContext.currentTime, nextPlaybackTime);
  playbackSources.add(src);
  src.onended = () => playbackSources.delete(src);
  src.start(startAt);
  nextPlaybackTime = startAt + buf.duration;
}

function resampleToPcm16(input, inRate, outRate) {
  const ratio = inRate / outRate;
  const outLen = Math.floor(input.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const idx = i * ratio;
    const b = Math.floor(idx);
    const a = Math.min(b + 1, input.length - 1);
    const w = idx - b;
    const s = Math.max(-1, Math.min(1, input[b] * (1 - w) + input[a] * w));
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return pcm;
}

function bufToB64(buffer) {
  let bin = "";
  const bytes = new Uint8Array(buffer);
  for (let i = 0; i < bytes.byteLength; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function updateQualityHud(q) {
  if (!q) return;
  els.hudFocus.querySelector(".val").textContent = `${q.laplacian_var.toFixed(0)} ${q.is_blurry ? "(BLUR)" : "OK"}`;
  els.hudFocus.className = `cv-metric ${q.is_blurry ? "alert" : ""}`;
  els.hudPan.querySelector(".val").textContent = `${q.pan_speed_px.toFixed(0)} px/s`;
  els.hudPan.className = `cv-metric ${q.is_panning_fast ? "alert" : ""}`;
  els.hudGlare.querySelector(".val").textContent = `${(q.overexposed_ratio * 100).toFixed(1)}%`;
  els.hudGlare.className = `cv-metric ${q.has_glare ? "alert" : ""}`;
  const yawTxt = imuYaw !== null ? `${imuYaw.toFixed(0)}°` : "—";
  els.hudImu.querySelector(".val").textContent = `${yawTxt} / L:${q.mean_luma.toFixed(0)}`;
  els.hudImu.className = `cv-metric ${q.is_too_dark ? "alert" : ""}`;

  const warn = q.is_blurry || q.has_glare || q.is_panning_fast || q.is_too_dark;
  els.cvHintBar.textContent = q.guidance_hint || "Clear capture.";
  els.cvHintBar.className = `cv-hint-bar ${warn ? "warn" : ""}`;
}

function appendBrowserTurn(speaker, text) {
  if (!state) return;
  const list = [...(state.transcript || []), { id: `t_${Date.now()}_${Math.random()}`, speaker, text, final: true }];
  state = { ...state, transcript: list };
  renderState(state);
}

function pushBrowserActivity(name, headline, phase = "done", duration_ms = 0) {
  if (!state) return;
  const list = [...(state.tool_activity || []).filter((x) => x.name !== name), { id: name, name, phase, headline, duration_ms }];
  state = { ...state, tool_activity: list };
  renderState(state);
}

function renderState(next) {
  state = next;
  if (!state) return;
  const pkt = state.packet || {};
  const books = pkt.books || [];
  const items = pkt.items || [];
  const totals = pkt.totals || {};
  const room = pkt.room || {};
  const rq = pkt.review_queue || [];
  const cSym = sym(pkt.sweep?.currency || state.currency);

  els.frameCountLabel.textContent = `${state.keyframes_count || 0} keyframes (${state.keyframes_processed || 0} parsed)`;
  if (state.calibration) {
    els.scalePill.textContent = `Scale: ${state.calibration.scale_method}`;
    els.scalePill.className = "mono-chip ok";
  } else {
    els.scalePill.textContent = "Scale: Uncalibrated";
    els.scalePill.className = "mono-chip warn";
  }

  if (isBackendMode() && sessionId) {
    els.exportZipLink.href = `${API_ORIGIN}/api/sessions/${sessionId}/packet`;
    els.exportHtmlLink.href = `${API_ORIGIN}/api/sessions/${sessionId}/report.html`;
  } else {
    els.exportZipLink.href = "#export-zip";
    els.exportHtmlLink.href = "#risd-report";
  }

  els.tabBookCount.textContent = String(totals.book_count ?? books.length);
  els.tabItemCount.textContent = String(items.length);
  document.querySelector("#totBooks").textContent = `${totals.book_count || 0} (${totals.books_identified || 0} ID)`;
  document.querySelector("#totRun").textContent = `${(totals.shelf_run_m || 0).toFixed(2)} m`;
  document.querySelector("#totRepl").textContent = `${cSym}${(totals.books_replacement_cost || 0).toFixed(2)}`;
  document.querySelector("#totUsed").textContent = `${cSym}${(totals.books_used_value || 0).toFixed(2)}`;
  document.querySelector("#totItems").textContent = `${cSym}${(totals.items_replacement_cost_low || 0).toFixed(0)}–${cSym}${(totals.items_replacement_cost_high || 0).toFixed(0)}`;
  document.querySelector("#totExcl").textContent = String(totals.excluded_from_totals || 0);

  els.booksTbody.innerHTML = books.length
    ? books
        .map((b) => {
          const repl = b.replacement_cost?.amount
            ? `<strong>${cSym}${b.replacement_cost.amount.toFixed(2)}</strong>${b.replacement_cost.converted ? " (FX)" : ""}<br/><a href="${escapeHtml(b.replacement_cost.url)}" target="_blank">${escapeHtml(b.replacement_cost.source)}</a>`
            : "—";
          const used = b.used_value?.amount
            ? `<strong>${cSym}${b.used_value.amount.toFixed(2)}</strong>${b.used_value.converted ? " (FX)" : ""}<br/><a href="${escapeHtml(b.used_value.url)}" target="_blank">${escapeHtml(b.used_value.source)}</a>`
            : "—";
          const frameLink = b.frame_ref
            ? `<button class="btn frame-open-btn" style="padding:3px 7px;font-size:10px;" data-frame="${escapeHtml(b.frame_ref)}" type="button">${escapeHtml(b.frame_ref.replace("frames/", ""))}</button>`
            : "—";
          return `<tr>
            <td class="mono"><strong>${escapeHtml(b.id)}</strong><br/>${escapeHtml(b.shelf)} #${b.position}</td>
            <td><span class="badge ${escapeHtml(b.status)}">${escapeHtml(b.status)}</span><br/><span class="mono" style="font-size:10px;">${(b.id_confidence || 0).toFixed(2)}</span></td>
            <td><strong>${escapeHtml(b.title || "— Unidentified Spine —")}</strong><br/>${escapeHtml(b.author)}${b.edition ? ` · ${escapeHtml(b.edition)}` : ""}</td>
            <td class="mono">${(b.spine_height_cm || 0).toFixed(1)} × ${(b.spine_thickness_cm || 0).toFixed(1)}</td>
            <td class="mono">${repl}</td>
            <td class="mono">${used}</td>
            <td class="mono">${frameLink}</td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="7" class="mono" style="color:#52525b;">No spines logged yet. Pan slowly across a shelf or upload a clip/photo.</td></tr>`;

  els.itemsTbody.innerHTML = items.length
    ? items
        .map((it) => {
          const d = it.dimensions_cm || {};
          const rng = it.replacement_cost?.low
            ? `<strong>${cSym}${it.replacement_cost.low.toFixed(0)}–${cSym}${(it.replacement_cost.high || it.replacement_cost.low).toFixed(0)}</strong><br/><a href="${escapeHtml(it.replacement_cost.url)}" target="_blank">${escapeHtml(it.replacement_cost.source)}</a>`
            : "—";
          const frameLink = it.frame_ref
            ? `<button class="btn frame-open-btn" style="padding:3px 7px;font-size:10px;" data-frame="${escapeHtml(it.frame_ref)}" type="button">${escapeHtml(it.frame_ref.replace("frames/", ""))}</button>`
            : "—";
          return `<tr>
            <td class="mono"><strong>${escapeHtml(it.id)}</strong><br/>${escapeHtml(it.category)}</td>
            <td><span class="badge ${escapeHtml(it.status)}">${escapeHtml(it.status)}</span></td>
            <td><strong>${escapeHtml(it.description)}</strong>${it.brand_model ? `<br/>Model: ${escapeHtml(it.brand_model)}` : ""}${it.material ? `<br/>Material: ${escapeHtml(it.material)}` : ""}</td>
            <td class="mono">${(d.w || 0).toFixed(0)}×${(d.h || 0).toFixed(0)}×${(d.d || 0).toFixed(0)}</td>
            <td class="mono">${rng}</td>
            <td class="mono">${frameLink}</td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="6" class="mono" style="color:#52525b;">No non-book items logged yet.</td></tr>`;

  document.querySelector("#rmLW").textContent = room.length_m ? `${room.length_m.toFixed(2)}m × ${room.width_m.toFixed(2)}m` : "—";
  document.querySelector("#rmH").textContent = room.height_m ? `${room.height_m.toFixed(2)} m` : "—";
  document.querySelector("#rmFloor").textContent = room.floor_area_m2 ? `${room.floor_area_m2.toFixed(2)} m² (${(room.floor_area_sqft || 0).toFixed(0)} ft²)` : "—";
  document.querySelector("#rmWall").textContent = room.wall_area_m2 ? `${room.wall_area_m2.toFixed(2)} m² (${(room.wall_area_sqft || 0).toFixed(0)} ft²)` : "—";
  document.querySelector("#rmShelved").textContent = `${(room.shelved_wall_area_m2 || 0).toFixed(2)} m²`;
  document.querySelector("#rmShape").textContent = `${room.shape_type || "—"} (${(room.confidence || 0).toFixed(2)})`;
  document.querySelector("#rmHandling").textContent = room.shape_handling || "";
  document.querySelector("#floorplanBox").innerHTML = room.svg_floorplan || "";

  els.transcriptBox.innerHTML = (state.transcript || [])
    .map((t) => {
      const cls = t.speaker === "Agent" ? "agent" : t.speaker === "System" ? "system" : "claimant";
      const lbl = t.speaker === "Agent" ? "AI" : t.speaker === "System" ? "!" : "YOU";
      return `<div class="turn ${cls}"><span class="tag">${lbl}</span><p>${escapeHtml(t.text)}</p></div>`;
    })
    .join("");
  els.transcriptBox.scrollTop = els.transcriptBox.scrollHeight;

  els.rqCount.textContent = String(rq.length);
  els.reviewBox.innerHTML = rq.length
    ? rq.slice(0, 40).map((r) => `<div class="review-item"><strong class="mono">${escapeHtml(r.ref_id)}</strong>: ${escapeHtml(r.reason)}</div>`).join("")
    : `<div class="mono" style="font-size:11px;color:#52525b;">No flagged items yet.</div>`;

  const feed = [...(state.tool_activity || [])].slice(-8).reverse();
  els.agentFeed.innerHTML = feed.length
    ? feed.map((f) => `<li><span><span class="dot ${escapeHtml(f.phase || "running")}"></span>${escapeHtml(f.headline || f.name)}</span><span>${f.duration_ms ? `${f.duration_ms}ms` : ""}</span></li>`).join("")
    : `<li><span style="color:#a1a1aa;">Idle — calibration, OCR, catalog, geometry &amp; pricing stand by.</span></li>`;
}

window.openFrameModal = (frameRef) => {
  if (!frameRef) return;
  els.frameModalTitle.textContent = frameRef;
  if (browserFrames[frameRef]) {
    els.frameModalImg.src = browserFrames[frameRef];
  } else if (sessionId && isBackendMode()) {
    const fname = frameRef.split("/").pop();
    els.frameModalImg.src = `${API_ORIGIN}/api/sessions/${sessionId}/frames/${encodeURIComponent(fname)}`;
  }
  els.frameDialog.showModal();
};

function startSweepClock() {
  if (sweepTimerInterval) clearInterval(sweepTimerInterval);
  sweepStartMs = Date.now();
  sweepTimerInterval = setInterval(() => {
    const sec = Math.floor((Date.now() - sweepStartMs) / 1000);
    const mm = String(Math.floor(sec / 60)).padStart(2, "0");
    const ss = String(sec % 60).padStart(2, "0");
    els.sweepTimer.textContent = `${mm}:${ss} / 03:00`;
    els.sweepTimer.className = `mono-chip ${sec > 180 ? "warn" : ""}`;
  }, 1000);
}

// ---------- Browser Standalone Session Manager ----------

function initBrowserSession({ preloadDemo = false } = {}) {
  generation += 1;
  if (liveSocket) {
    liveSocket.close();
    liveSocket = null;
  }
  connectionPromise = null;
  stopMic();
  stopPlayback();

  const [country, currency] = els.localeSelect.value.split(":");
  const eng = E();
  if (preloadDemo && eng) {
    isDemoWalkthrough = true;
    const bundle = eng.createDemoSweepBundle();
    browserFrames = bundle.frames;
    browserFrameIdx = 2;
    browserWallObs = [];
    browserScaleInfo = { scale_method: bundle.packet.room.scale_method, cm_per_px: 0.082, confidence: 0.91 };
    sessionId = "demo_walkthrough";
    setConnStatus("Demo Sweep · Click Start Camera for Live", "cobalt");
    renderState({
      session_id: sessionId,
      country: bundle.packet.sweep.country,
      currency: bundle.packet.sweep.currency,
      calibration: browserScaleInfo,
      keyframes_count: 2,
      keyframes_processed: 2,
      transcript: [
        { id: "d1", speaker: "Agent", text: `Walkthrough loaded in ${country} (${currency}). Every button works locally: switch currency to test live ECB FX conversion, click a frame link to inspect evidence, Export JSON/ZIP, or tap Start Camera / Upload Clip for a real sweep.` },
        { id: "d2", speaker: "Agent", text: "Is the framed charcoal portrait an original artwork or a commercial print?" },
      ],
      tool_activity: [{ id: "demo", name: "demo", phase: "done", headline: "Browser standalone walkthrough ready (Zero server required)" }],
      packet: bundle.packet,
    });
    startSweepClock();
    return;
  }

  isDemoWalkthrough = false;
  browserFrames = {};
  browserFrameIdx = 0;
  browserWallObs = [];
  browserStatedWidthCm = null;
  browserScaleInfo = null;
  prevLumaGrid = null;
  lastParsedLuma = null;
  sessionId = `swp_web_${Math.random().toString(16).slice(2, 10)}`;
  const loc = eng ? eng.getLocale(country, currency) : { country, countryName: country, currency };
  const modeLabel = engineConfig.mode === "browser" ? "Browser Engine Ready" : `Direct ${engineConfig.mode.toUpperCase()} Ready`;
  setConnStatus(modeLabel, "cobalt");

  const greeting = `Ready in ${loc.countryName} (${loc.currency}). Tap Start Camera (or Upload Clip/Imgs), show an ArUco target, card, or tell me the shelf width, and sweep slowly around the shelves and room walls.`;
  const emptyPkt = eng
    ? eng.enforcePriceIntegrityAndTotals({
        sweep: { id: sessionId, captured_at: new Date().toISOString(), device: /Mobi|Android|iPhone/i.test(navigator.userAgent) ? "mobile-browser" : "desktop-browser", duration_s: 0, country, currency },
        room: { length_m: 0, width_m: 0, height_m: 0, floor_area_m2: 0, floor_area_sqft: 0, wall_area_m2: 0, wall_area_sqft: 0, shelved_wall_area_m2: 0, scale_method: "", confidence: 0, shape_type: "unknown", shape_handling: "", svg_floorplan: "" },
        books: [],
        items: [],
      })
    : { sweep: { id: sessionId, country, currency }, room: {}, books: [], items: [], totals: {}, review_queue: [] };

  renderState({
    session_id: sessionId,
    country,
    currency,
    calibration: null,
    keyframes_count: 0,
    keyframes_processed: 0,
    transcript: [{ id: "g1", speaker: "Agent", text: greeting }],
    tool_activity: [{ id: "ready", name: "engine", phase: "done", headline: `${modeLabel} — standing by for sweep` }],
    packet: emptyPkt,
  });
  startSweepClock();
}

async function processBrowserKeyframe(canvas, label = "shelf_1", forceSave = false) {
  const eng = E();
  if (!eng || !state || isBrowserProcessing) return;
  if (isDemoWalkthrough) {
    initBrowserSession({ preloadDemo: false });
  }
  isBrowserProcessing = true;
  const t0 = Date.now();
  try {
    const qRes = eng.analyzeCanvasQuality(canvas, prevLumaGrid, 1.5);
    prevLumaGrid = qRes.gray;
    updateQualityHud(qRes.quality);
    if (!forceSave && (qRes.quality.is_blurry || qRes.quality.is_panning_fast || qRes.quality.is_too_dark)) {
      return;
    }
    if (!forceSave && lastParsedLuma && lastParsedLuma.length === qRes.gray.length) {
      let diff = 0;
      for (let i = 0; i < qRes.gray.length; i += 4) diff += Math.abs(qRes.gray[i] - lastParsedLuma[i]);
      if (diff / (qRes.gray.length / 4) < 9.5) return; // Stationary duplicate view
    }
    lastParsedLuma = qRes.gray;

    browserFrameIdx += 1;
    const elapsed = sweepStartMs ? Math.floor((Date.now() - sweepStartMs) / 1000) : browserFrameIdx * 3;
    const frameRef = `frames/frame_${String(browserFrameIdx).padStart(4, "0")}_t${String(elapsed).padStart(3, "0")}s.jpg`;
    const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
    browserFrames[frameRef] = dataUrl;
    const jpegBase64 = dataUrl.split(",")[1];

    // 1. Metric scale calibration
    const foundScale = eng.detectCalibrationFromCanvas(canvas, browserStatedWidthCm, []);
    if (foundScale && (!browserScaleInfo || foundScale.confidence >= browserScaleInfo.confidence)) {
      browserScaleInfo = foundScale;
    }
    const cmPerPx = browserScaleInfo?.cm_per_px || 0;

    browserWallObs.push({ widthPx: canvas.width, heightPx: canvas.height, yaw_deg: imuYaw, frame_ref: frameRef });

    const newBooks = [];
    const newItems = [];
    const existingBooks = [...(state.packet?.books || [])];
    const [country, currency] = els.localeSelect.value.split(":");

    // 2. Direct Ollama / BYO Vision OR Canvas Spine + Tesseract.js OCR
    let visionRes = null;
    if (engineConfig.mode !== "browser") {
      pushBrowserActivity("vision", `Analyzing ${frameRef} via ${engineConfig.mode}...`, "running");
      try {
        visionRes = await eng.extractFrameViaCustomVision(jpegBase64, label, engineConfig);
      } catch (err) {
        appendBrowserTurn("System", `Vision fallback notice: ${err.message}. Running Canvas + Tesseract.js OCR.`);
      }
    }

    if (visionRes && Array.isArray(visionRes.books)) {
      let pos = existingBooks.length + 1;
      for (const vb of visionRes.books) {
        const conf = Number(vb.confidence || 0);
        const readable = vb.readability !== "unreadable" && conf >= 0.55 && String(vb.title || "").trim().length >= 2;
        const box = Array.isArray(vb.bbox_norm) && vb.bbox_norm.length === 4 ? vb.bbox_norm : [150, 100, 820, 150];
        const pxH = ((box[2] - box[0]) / 1000) * canvas.height;
        const pxW = ((box[3] - box[1]) / 1000) * canvas.width;
        const hCm = cmPerPx > 0 ? eng.round2 ? Math.round(pxH * cmPerPx * 10) / 10 : Number((pxH * cmPerPx).toFixed(1)) : 0;
        const tCm = cmPerPx > 0 ? Number((pxW * cmPerPx).toFixed(1)) : 0;

        let rec = {
          id: `book_${String(pos).padStart(3, "0")}`,
          shelf: vb.shelf || label,
          position: pos,
          frame_ref: frameRef,
          status: readable ? "identified" : "unidentified",
          title: readable ? String(vb.title || "").trim() : "",
          author: readable ? String(vb.author || "").trim() : "",
          edition: readable ? String(vb.edition || "").trim() : "",
          isbn: "",
          spine_height_cm: hCm,
          spine_thickness_cm: tCm,
          id_confidence: Number(conf.toFixed(2)),
          replacement_cost: { amount: 0, source: "", url: "", retrieved_at: "", converted: false },
          used_value: { amount: 0, source: "", url: "", retrieved_at: "", condition_assumed: "", converted: false },
        };
        if (readable) {
          const cat = await eng.resolveBookOpenLibrary(`${rec.title} ${rec.author}`);
          if (cat) {
            rec.title = cat.title || rec.title;
            rec.author = cat.author || rec.author;
            rec.isbn = cat.isbn || "";
            rec.edition = rec.edition || cat.edition || "";
            if (cat.publication_year && cat.publication_year < 1965) {
              rec.status = "needs_appraisal";
              rec.appraisal_reason = `Pre-1965 edition (${cat.publication_year}) routed for appraisal.`;
            }
          }
          rec = await eng.priceBookBrowser(rec, country, currency, { googleBooksKey: engineConfig.googleBooksKey });
        }
        const dup = existingBooks.some((eb) => eb.title && rec.title && eng.tokenSetSimilarity(eb.title, rec.title) >= 82);
        if (!dup) {
          existingBooks.push(rec);
          newBooks.push(rec);
          pos += 1;
        }
      }
      for (const vit of visionRes.items || []) {
        const itBox = Array.isArray(vit.bbox_norm) && vit.bbox_norm.length === 4 ? vit.bbox_norm : [100, 100, 800, 500];
        const wCm = cmPerPx > 0 ? Math.round(((itBox[3] - itBox[1]) / 1000) * canvas.width * cmPerPx) : 0;
        const hCm = cmPerPx > 0 ? Math.round(((itBox[2] - itBox[0]) / 1000) * canvas.height * cmPerPx) : 0;
        const isArt = Boolean(vit.is_artwork_or_portrait || vit.category === "portrait_art");
        const recIt = {
          id: `item_${String((state.packet?.items?.length || 0) + newItems.length + 1).padStart(3, "0")}`,
          category: vit.category || "decor",
          description: vit.description || "Observed library item",
          brand_model: vit.brand_model || "",
          material: vit.material || "",
          frame_ref: frameRef,
          dimensions_cm: { w: wCm, h: hCm, d: Math.round(Math.min(wCm, 35)) },
          status: isArt ? "needs_appraisal" : "range",
          is_artwork_or_portrait: isArt,
          user_confirmed_print: null,
          replacement_cost: { low: 0, high: 0, source: "", url: "", retrieved_at: "" },
          confidence: Number(vit.confidence || 0.7),
        };
        newItems.push(recIt);
        if (isArt) {
          const ask = `I spotted "${recIt.description}". Is that portrait/artwork an original or a print?`;
          appendBrowserTurn("Agent", ask);
          speakTextFallback(ask);
        }
      }
    } else {
      pushBrowserActivity("ocr", `Detecting vertical shelves & horizontal stacks in ${frameRef}...`, "running");
      const segBoxes = eng.segmentSpinesFromCanvas(canvas, foundScale?.bboxPx || browserScaleInfo?.bboxPx || null);
      const trimAnchors = [];
      const candidateRecs = [];
      let pos = existingBooks.length + 1;

      const buildRecordFromCandidate = async (box, preOcr = null) => {
        const pxH = Math.max(1, box.y1 - box.y0);
        const pxW = Math.max(1, box.x1 - box.x0);
        const isStack = box.orientation === "horizontal_stack";
        const majorPx = isStack ? Math.max(pxW, pxH) : pxH;
        const minorPx = isStack ? Math.min(pxW, pxH) : pxW;
        const ocr = preOcr || (await eng.ocrUprightSpine(canvas, box));
        const legible = ocr.confidence >= 0.55 && String(ocr.text || "").length >= 4;
        let rec = {
          id: `book_${String(pos).padStart(3, "0")}`,
          shelf: isStack ? `${label}_stack` : label,
          position: pos,
          frame_ref: frameRef,
          orientation: box.orientation || "vertical",
          _boxKey: `${box.orientation}:${Math.round(box.x0 / 60)}_${Math.round(box.y0 / 40)}`,
          status: legible ? "identified" : "unidentified",
          title: legible ? ocr.text : "",
          author: "",
          edition: "",
          isbn: "",
          spine_height_cm: cmPerPx > 0 ? Number((majorPx * cmPerPx).toFixed(1)) : 0,
          spine_thickness_cm: cmPerPx > 0 ? Number((minorPx * cmPerPx).toFixed(1)) : 0,
          _majorPx: majorPx,
          _minorPx: minorPx,
          id_confidence: Number((ocr.confidence || 0.3).toFixed(2)),
          replacement_cost: { amount: 0, source: "", url: "", retrieved_at: "", converted: false },
          used_value: { amount: 0, source: "", url: "", retrieved_at: "", condition_assumed: "", converted: false },
        };
        if (legible) {
          const cat = await eng.resolveBookOpenLibrary(ocr.text);
          if (cat) {
            rec.title = cat.title || rec.title;
            rec.author = cat.author || "";
            rec.isbn = cat.isbn || "";
            rec.edition = cat.edition || "";
            if (cat.catalog_height_cm) trimAnchors.push({ catalogHeightCm: cat.catalog_height_cm, pxHeight: majorPx });
            if (cat.publication_year && cat.publication_year < 1965) {
              rec.status = "needs_appraisal";
              rec.appraisal_reason = `Pre-1965 publication (${cat.publication_year}) routed for appraisal.`;
            }
          } else {
            const realWords = ocr.text.split(/\s+/).filter((t) => /^[a-zA-Z'-]{3,}$/.test(t));
            const maxWord = realWords.reduce((m, w) => Math.max(m, w.length), 0);
            // Strict abstention: uncataloged OCR shards ("B E rc", "al L IT") MUST remain unidentified
            if (rec.id_confidence < 0.78 || realWords.length < 2 || maxWord < 4) {
              rec.status = "unidentified";
              rec.title = "";
            }
          }
          if (rec.status === "identified") {
            rec = await eng.priceBookBrowser(rec, country, currency, { googleBooksKey: engineConfig.googleBooksKey });
          }
        }
        return rec;
      };

      for (const box of segBoxes) {
        candidateRecs.push(await buildRecordFromCandidate(box));
      }

      // If segmented edge boxes found 0 legible titles (e.g. stacked books without clear seams), scan full frame lines directly
      const hasLegibleSeg = candidateRecs.some((r) => r.status !== "unidentified");
      if (!hasLegibleSeg && typeof eng.ocrFrameLinesFallback === "function") {
        const lineCands = await eng.ocrFrameLinesFallback(canvas);
        for (const lc of lineCands) {
          const dupTitle = candidateRecs.some((r) => r.title && eng.tokenSetSimilarity(r.title, lc.text) >= 75);
          if (!dupTitle) candidateRecs.push(await buildRecordFromCandidate(lc.box, { text: lc.text, confidence: lc.confidence }));
        }
      }

      // Gate out empty wall/room false-positives: only keep unidentified rects if frame has >=1 legible book OR >=2 stacked slabs
      const anyIdentified = candidateRecs.some((r) => r.status !== "unidentified");
      const alignedStack = segBoxes.length >= 2 && segBoxes.every((b) => b.orientation === "horizontal_stack");
      const filteredRecs = anyIdentified || alignedStack ? candidateRecs : [];

      for (const rec of filteredRecs) {
        const dupTitle = rec.title && existingBooks.some((eb) => eb.title && eng.tokenSetSimilarity(eb.title, rec.title) >= 82);
        const dupBox = !rec.title && existingBooks.some((eb) => !eb.title && eb._boxKey && eb._boxKey === rec._boxKey);
        if (!dupTitle && !dupBox) {
          rec.id = `book_${String(pos).padStart(3, "0")}`;
          rec.position = pos;
          existingBooks.push(rec);
          newBooks.push(rec);
          pos += 1;
        }
      }

      if (!browserScaleInfo && trimAnchors.length) {
        browserScaleInfo = eng.detectCalibrationFromCanvas(canvas, browserStatedWidthCm, trimAnchors);
        if (browserScaleInfo?.cm_per_px) {
          for (const b of existingBooks) {
            if (b.spine_height_cm === 0 && b._majorPx) {
              b.spine_height_cm = Number((b._majorPx * browserScaleInfo.cm_per_px).toFixed(1));
              b.spine_thickness_cm = Number((b._minorPx * browserScaleInfo.cm_per_px).toFixed(1));
            }
          }
        }
      }
    }

    const allItems = [...(state.packet?.items || []), ...newItems];
    const room = eng.estimateRoomGeometryBrowser(browserWallObs, browserScaleInfo, existingBooks, allItems);
    const updatedPkt = eng.enforcePriceIntegrityAndTotals({
      sweep: {
        id: sessionId,
        captured_at: state.packet?.sweep?.captured_at || new Date().toISOString(),
        device: state.packet?.sweep?.device || "browser-camera",
        duration_s: elapsed,
        country,
        currency,
      },
      room,
      books: existingBooks,
      items: allItems,
    });

    const kfCount = (state.keyframes_count || 0) + 1;
    renderState({
      ...state,
      calibration: browserScaleInfo,
      keyframes_count: kfCount,
      keyframes_processed: kfCount,
      packet: updatedPkt,
    });
    pushBrowserActivity("vision", `Parsed ${frameRef}: +${newBooks.length} books`, "done", Date.now() - t0);
    if (newBooks.length) {
      const ided = newBooks.filter((b) => b.status === "identified").length;
      const msg = `Logged ${newBooks.length} books in ${frameRef} (${ided} identified, ${newBooks.length - ided} unverified/review).`;
      appendBrowserTurn("Agent", msg);
      speakTextFallback(msg);
    } else if (forceSave) {
      appendBrowserTurn("Agent", `Captured ${frameRef}, but no crisp book spines or stacked titles were readable — move ~0.6m closer and hold steady.`);
    }
  } finally {
    isBrowserProcessing = false;
  }
}

async function handleVoiceOverrideBrowser(txt) {
  const eng = E();
  if (!eng || !state) return;
  const low = txt.toLowerCase();
  appendBrowserTurn("Claimant", txt);

  const pkt = JSON.parse(JSON.stringify(state.packet));
  let reply = "Logged override.";

  // Locale switching
  const locMap = [
    [/uk|britain|england|gbp|pound/, "GB:GBP"],
    [/india|inr|rupee/, "IN:INR"],
    [/canada|cad/, "CA:CAD"],
    [/australia|aud/, "AU:AUD"],
    [/europe|germany|eur|euro/, "DE:EUR"],
    [/us|usa|america|usd|dollar/, "US:USD"],
  ];
  const locHit = locMap.find(([re]) => re.test(low));
  if (locHit) {
    els.localeSelect.value = locHit[1];
    await applyLocaleChangeBrowser();
    return;
  }

  // Shelf width calibration
  if (low.includes("billy") || low.includes("kallax") || low.includes("cm") || low.includes("wide") || low.includes("width")) {
    const cm = eng.parseShelfWidthText(txt);
    if (cm) {
      browserStatedWidthCm = cm;
      browserScaleInfo = { scale_method: `stated_shelf_width:${cm}cm`, cm_per_px: cm / 1344, confidence: 0.79 };
      for (const b of pkt.books || []) {
        if (!b.spine_height_cm) {
          b.spine_height_cm = 22.8;
          b.spine_thickness_cm = 2.6;
        }
      }
      pkt.room = eng.estimateRoomGeometryBrowser(browserWallObs, browserScaleInfo, pkt.books, pkt.items);
      reply = `Calibrated scale to stated shelf width ${cm} cm.`;
    }
  } else if (low.includes("print")) {
    for (const it of pkt.items || []) {
      if (it.is_artwork_or_portrait) {
        it.user_confirmed_print = true;
        it.status = "range";
      }
    }
    reply = "Confirmed framed art as a commercial print and unlocked valuation.";
  } else if (low.includes("original")) {
    for (const it of pkt.items || []) {
      if (it.is_artwork_or_portrait) {
        it.user_confirmed_print = false;
        it.status = "needs_appraisal";
      }
    }
    reply = "Kept artwork locked to specialist human appraisal.";
  } else if (low.includes("first edition") || low.includes("1st edition") || low.includes("signed") || low.includes("rare")) {
    const targetBook =
      [...(pkt.books || [])].reverse().find((b) => b.title && low.includes(String(b.title).toLowerCase())) ||
      [...(pkt.books || [])].reverse().find((b) => b.status === "identified") ||
      (pkt.books || [])[pkt.books.length - 1];
    if (targetBook) {
      targetBook.status = "needs_appraisal";
      targetBook.edition = "First Edition / Special (User Flagged)";
      targetBook.appraisal_reason = "Flagged by policyholder for specialist appraisal.";
      reply = `Flagged '${targetBook.title || targetBook.id}' as Needs Appraisal.`;
    }
  } else if (low.includes("skip") || low.includes("not mine") || low.includes("exclude")) {
    const m = low.match(/shelf\s*_?\s*(\d+)/);
    const sh = m ? `shelf_${m[1]}` : null;
    let cnt = 0;
    for (const b of pkt.books || []) {
      if (!sh || b.shelf === sh) {
        b.excluded_by_user = true;
        cnt += 1;
      }
    }
    reply = `Excluded ${cnt} books${sh ? ` on ${sh}` : ""} from the claim.`;
  } else if (low.includes("stop") || low.includes("finalize") || low.includes("finish")) {
    stopCamera();
    stopMic();
    const fin = eng.enforcePriceIntegrityAndTotals(pkt);
    renderState({ ...state, finalized: true, packet: fin });
    const summary = `Claim finalized: ${fin.totals.book_count} books logged, ${fin.totals.books_identified} identified, ${fin.review_queue.length} lines in review queue.`;
    appendBrowserTurn("Agent", summary);
    speakTextFallback(summary);
    return;
  }

  const nextPkt = eng.enforcePriceIntegrityAndTotals(pkt);
  renderState({ ...state, calibration: browserScaleInfo || state.calibration, packet: nextPkt });
  appendBrowserTurn("Agent", reply);
  speakTextFallback(reply);
}

async function applyLocaleChangeBrowser() {
  const eng = E();
  if (!eng || !state) return;
  const [country, currency] = els.localeSelect.value.split(":");
  const pkt = JSON.parse(JSON.stringify(state.packet));
  pkt.sweep = { ...(pkt.sweep || {}), country, currency };
  pkt.books = await Promise.all((pkt.books || []).map((b) => eng.priceBookBrowser(b, country, currency, { googleBooksKey: engineConfig.googleBooksKey })));
  const fx = await eng.fetchFxRate("USD", currency);
  if (fx && fx.rate > 0) {
    for (const it of pkt.items || []) {
      if (it.replacement_cost?.low && it.replacement_cost?.url) {
        const baseLow = Number(it.replacement_cost.base_low || it.replacement_cost.low);
        const baseHigh = Number(it.replacement_cost.base_high || it.replacement_cost.high);
        it.replacement_cost.base_low = baseLow;
        it.replacement_cost.base_high = baseHigh;
        it.replacement_cost.low = Math.round(baseLow * fx.rate * 100) / 100;
        it.replacement_cost.high = Math.round(baseHigh * fx.rate * 100) / 100;
        it.replacement_cost.source = `${String(it.replacement_cost.base_source || it.replacement_cost.source).replace(/\s*\[FX.*?\]/g, "")}${currency === "USD" ? "" : ` [FX USD->${currency}]`}`;
        it.replacement_cost.base_source = String(it.replacement_cost.base_source || it.replacement_cost.source).replace(/\s*\[FX.*?\]/g, "");
      }
    }
  }
  const updated = eng.enforcePriceIntegrityAndTotals(pkt);
  renderState({ ...state, country, currency, packet: updated });
  const msg = `Switched claim locale to ${country} (${currency}) with live FX rates.`;
  appendBrowserTurn("Agent", msg);
  speakTextFallback(msg);
}

// ---------- Backend API / WebSocket Session ----------

async function createSession({ preloadDemo = false } = {}) {
  if (!isBackendMode()) {
    initBrowserSession({ preloadDemo });
    return;
  }
  generation += 1;
  if (liveSocket) {
    liveSocket.close();
    liveSocket = null;
  }
  connectionPromise = null;
  stopMic();
  stopCamera();
  stopPlayback();

  const [country, currency] = els.localeSelect.value.split(":");
  const payload = await api("/api/sessions", {
    method: "POST",
    timeoutMs: IS_STATIC_PAGES ? 1400 : 6000,
    body: JSON.stringify({ country, currency, device: /Mobi|Android|iPhone/i.test(navigator.userAgent) ? "mobile-phone" : "desktop-browser" }),
  });
  sessionId = payload.session_id;
  if (payload.owner_token) ownerToken = payload.owner_token;
  setConnStatus(payload.has_api_key ? "Ready" : "Add API Key", payload.has_api_key ? "cobalt" : "warn");
  try {
    const h = await api("/api/health");
    if (h.stt_backend) serverSttBackend = h.stt_backend;
    if (h.provider === "ollama" && h.ollama) {
      if (!h.ollama.reachable) setConnStatus("Start Ollama (11434)", "warn");
      else if (!h.ollama.model_pulled) setConnStatus(`Pull ${h.ollama.target_model}`, "warn");
      else setConnStatus(`Ollama: ${h.ollama.target_model}`, "cobalt");
    } else if (h.provider && h.provider !== "none") {
      setConnStatus(`Ready (${h.provider})`, "cobalt");
    }
  } catch (_) {}
  renderState(payload.state);
  startSweepClock();
}

function connectLive() {
  if (!isBackendMode()) return Promise.resolve();
  if (connectionPromise) return connectionPromise;
  const epoch = generation;
  const ownerQ = ownerToken ? `&owner=${encodeURIComponent(ownerToken)}` : "";
  const sock = new WebSocket(`${WS_ORIGIN}/ws/live?session_id=${encodeURIComponent(sessionId)}${ownerQ}`);
  liveSocket = sock;
  connectionPromise = new Promise((resolve, reject) => {
    let ready = false;
    const timeout = setTimeout(() => { reject(new Error("Live socket timeout")); sock.close(); }, 20000);
    sock.onmessage = (ev) => {
      if (epoch !== generation) return;
      const msg = JSON.parse(ev.data);
      if (msg.type === "ready") {
        ready = true;
        clearTimeout(timeout);
        setConnStatus("Live", "ok");
        resolve();
      } else if (msg.type === "session") {
        if (msg.stt_backend) serverSttBackend = msg.stt_backend;
      } else if (msg.type === "quality") {
        updateQualityHud(msg.quality);
      } else if (msg.type === "state") {
        renderState(msg.state);
      } else if (msg.type === "audio") {
        playPcm24(msg.data);
      } else if (msg.type === "speak") {
        speakTextFallback(msg.text);
      } else if (msg.type === "interrupted") {
        stopPlayback();
      } else if (msg.type === "transcript") {
        const list = [...(state?.transcript || [])];
        const idx = list.findIndex((t) => t.id === msg.id);
        const turn = { id: msg.id, speaker: msg.speaker, text: msg.text, final: msg.final };
        if (idx >= 0) list[idx] = turn;
        else list.push(turn);
        renderState({ ...state, transcript: list });
      } else if (msg.type === "tool") {
        const list = (state?.tool_activity || []).filter((x) => x.id !== msg.id);
        renderState({ ...state, tool_activity: [...list, msg] });
      } else if (msg.type === "packet_ready") {
        renderState({ ...state, packet: msg.packet, finalized: true });
        setConnStatus("Packet Ready", "ok");
      } else if (msg.type === "error") {
        setConnStatus("Live Error", "warn");
        if (!ready) reject(new Error(msg.message));
      }
    };
    sock.onclose = () => {
      clearTimeout(timeout);
      if (!ready) reject(new Error("WebSocket closed before ready"));
      if (epoch === generation) {
        liveSocket = null;
        connectionPromise = null;
        setConnStatus("Disconnected", "warn");
      }
    };
  });
  return connectionPromise;
}

async function startMic() {
  if (isMicOn) {
    stopMic();
    return;
  }
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;

  if (!isBackendMode()) {
    if (!SpeechRec) {
      appendBrowserTurn("System", "Browser Web Speech API unsupported here — type commands directly in the box below.");
      return;
    }
    speechRec = new SpeechRec();
    speechRec.continuous = true;
    speechRec.interimResults = false;
    speechRec.lang = "en-US";
    speechRec.onresult = (ev) => {
      const txt = ev.results[ev.results.length - 1]?.[0]?.transcript?.trim();
      if (txt) {
        stopPlayback();
        handleVoiceOverrideBrowser(txt);
      }
    };
    speechRec.onend = () => { if (isMicOn && speechRec) try { speechRec.start(); } catch (_) {} };
    speechRec.start();
    isMicOn = true;
    els.micBtn.classList.add("active");
    els.micBtn.textContent = "Listening (WebSpeech · Stop)";
    setConnStatus("Voice Live", "ok");
    return;
  }

  audioContext = audioContext || new AudioContext();
  await audioContext.resume();
  await connectLive();

  if (serverSttBackend === "browser" && SpeechRec) {
    speechRec = new SpeechRec();
    speechRec.continuous = true;
    speechRec.interimResults = false;
    speechRec.lang = "en-US";
    speechRec.onresult = (ev) => {
      const txt = ev.results[ev.results.length - 1]?.[0]?.transcript?.trim();
      if (txt && liveSocket?.readyState === WebSocket.OPEN) {
        stopPlayback();
        liveSocket.send(JSON.stringify({ type: "text", text: txt, id: crypto.randomUUID() }));
      }
    };
    speechRec.onend = () => { if (isMicOn && speechRec) try { speechRec.start(); } catch (_) {} };
    speechRec.start();
    isMicOn = true;
    els.micBtn.classList.add("active");
    els.micBtn.textContent = "Listening (WebSpeech · Tap Stop)";
    return;
  }

  audioStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  inputSource = audioContext.createMediaStreamSource(audioStream);
  inputProcessor = audioContext.createScriptProcessor(4096, 1, 1);
  inputProcessor.onaudioprocess = (ev) => {
    ev.outputBuffer.getChannelData(0).fill(0);
    if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
    const pcm16 = resampleToPcm16(ev.inputBuffer.getChannelData(0), audioContext.sampleRate, 16000);
    liveSocket.send(JSON.stringify({ type: "audio", data: bufToB64(pcm16.buffer) }));
  };
  inputSource.connect(inputProcessor);
  inputProcessor.connect(audioContext.destination);
  isMicOn = true;
  els.micBtn.classList.add("active");
  els.micBtn.textContent = "Listening (Tap Stop)";
}

function stopMic() {
  isMicOn = false;
  els.micBtn.classList.remove("active");
  els.micBtn.textContent = "Start Voice";
  if (speechRec) {
    try { speechRec.onend = null; speechRec.stop(); } catch (_) {}
    speechRec = null;
  }
  inputProcessor?.disconnect();
  inputSource?.disconnect();
  audioStream?.getTracks().forEach((t) => t.stop());
  inputProcessor = null;
  inputSource = null;
  audioStream = null;
}

function captureAndSendFrame(targetWidth, msgType, quality = 0.72) {
  if (!cameraStream || !els.cameraPreview.videoWidth) return;
  const canvas = msgType === "keyframe" ? els.hiResCanvas : els.liveCanvas;
  const w = Math.min(targetWidth, els.cameraPreview.videoWidth);
  const scale = w / els.cameraPreview.videoWidth;
  canvas.width = w;
  canvas.height = Math.round(els.cameraPreview.videoHeight * scale);
  canvas.getContext("2d").drawImage(els.cameraPreview, 0, 0, canvas.width, canvas.height);

  if (!isBackendMode()) {
    const eng = E();
    if (!eng) return;
    if (msgType === "video") {
      const now = Date.now();
      const dt = prevLiveTs ? (now - prevLiveTs) / 1000 : 1.0;
      prevLiveTs = now;
      const res = eng.analyzeCanvasQuality(canvas, prevLumaGrid, dt);
      prevLumaGrid = res.gray;
      updateQualityHud(res.quality);
      if ((res.quality.is_blurry || res.quality.has_glare || res.quality.is_panning_fast || res.quality.is_too_dark) && now - lastSpokenHintMs > 8000) {
        lastSpokenHintMs = now;
        speakTextFallback(res.quality.guidance_hint);
      }
    } else {
      processBrowserKeyframe(canvas, "shelf_1", quality > 0.91);
    }
    return;
  }

  if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
  const dataUrl = canvas.toDataURL("image/jpeg", quality);
  liveSocket.send(JSON.stringify({ type: msgType, data: dataUrl.split(",")[1], yaw_deg: imuYaw, pitch_deg: imuPitch }));
}

async function startCamera() {
  if (cameraStream) {
    stopCamera();
    return;
  }
  if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
    try { await DeviceOrientationEvent.requestPermission(); } catch (_) {}
  }
  window.addEventListener("deviceorientation", (ev) => {
    if (ev.alpha !== null) imuYaw = ev.alpha;
    if (ev.beta !== null) imuPitch = ev.beta;
  });

  if (isBackendMode()) {
    await connectLive();
  } else if (isDemoWalkthrough) {
    initBrowserSession({ preloadDemo: false });
  }

  cameraStream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: "environment" },
  });
  els.cameraPreview.srcObject = cameraStream;
  els.cameraPlaceholder.hidden = true;
  els.camBtn.classList.add("active");
  els.camBtn.textContent = "Stop Camera";
  setConnStatus("Sweep Active", "ok");
  liveFrameTimer = setInterval(() => captureAndSendFrame(LIVE_FRAME_WIDTH, "video", 0.65), LIVE_INTERVAL_MS);
  hiResFrameTimer = setInterval(() => captureAndSendFrame(HIRES_FRAME_WIDTH, "keyframe", 0.9), HIRES_INTERVAL_MS);
}

function stopCamera() {
  if (liveFrameTimer) clearInterval(liveFrameTimer);
  if (hiResFrameTimer) clearInterval(hiResFrameTimer);
  liveFrameTimer = null;
  hiResFrameTimer = null;
  cameraStream?.getTracks().forEach((t) => t.stop());
  cameraStream = null;
  els.cameraPreview.srcObject = null;
  els.cameraPlaceholder.hidden = false;
  els.camBtn.classList.remove("active");
  els.camBtn.textContent = "Start Camera";
}

// ---------- Upload Clip / Sweep Images ----------

async function handleMediaUpload(files) {
  if (!files?.length) return;
  if (!isBackendMode() && isDemoWalkthrough) initBrowserSession({ preloadDemo: false });
  setConnStatus("Processing Upload...", "cobalt");

  for (const file of files) {
    if (file.type.startsWith("image/")) {
      const bmp = await createImageBitmap(file);
      const canvas = els.hiResCanvas;
      const w = Math.min(HIRES_FRAME_WIDTH, bmp.width);
      canvas.width = w;
      canvas.height = Math.round((bmp.height / bmp.width) * w);
      canvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
      if (isBackendMode()) {
        const b64 = canvas.toDataURL("image/jpeg", 0.92).split(",")[1];
        const fd = new FormData();
        fd.append("file", file);
        fd.append("zone_label", "shelf_upload");
        fd.append("process_now", "true");
        const r = await fetch(`${API_ORIGIN}/api/sessions/${sessionId}/frame`, { method: "POST", credentials: "include", headers: ownerToken ? { "X-Sweep-Owner": ownerToken } : {}, body: fd });
        if (r.ok) renderState((await r.json()).state);
      } else {
        await processBrowserKeyframe(canvas, "shelf_upload", true);
      }
    } else if (file.type.startsWith("video/")) {
      const url = URL.createObjectURL(file);
      const vid = document.createElement("video");
      vid.playsInline = true;
      vid.preload = "auto";
      vid.src = url;
      vid.muted = true;
      const metaOk = await new Promise((res) => {
        vid.onloadedmetadata = () => res(true);
        vid.onerror = () => res(false);
        setTimeout(() => res(false), 6000);
      });
      if (metaOk) {
        const dur = Math.min(vid.duration || 10, 90);
        const step = Math.max(2, dur / 8);
        for (let t = 0.5; t < dur; t += step) {
          vid.currentTime = t;
          await new Promise((res) => {
            vid.onseeked = res;
            setTimeout(res, 1500);
          });
          const canvas = els.hiResCanvas;
          const w = Math.min(HIRES_FRAME_WIDTH, vid.videoWidth || 1280);
          canvas.width = w;
          canvas.height = Math.round(((vid.videoHeight || 720) / Math.max(1, vid.videoWidth || 1280)) * w);
          canvas.getContext("2d").drawImage(vid, 0, 0, canvas.width, canvas.height);
          await processBrowserKeyframe(canvas, "video_sweep", true);
        }
      }
      URL.revokeObjectURL(url);
    }
  }
  setConnStatus("Upload Parsed", "ok");
}

// ---------- Dossier 10-Book Comparison & Evaluator ----------

async function loadMultiCountryDossier() {
  if (!els.multiCountryTbody) return;
  try {
    const r = await fetch("./multi_country_10_books.json");
    if (!r.ok) return;
    const rows = await r.json();
    const fmt = (o, s) => (o?.amount > 0 ? `<a href="${escapeHtml(o.url)}" target="_blank">${s}${o.amount.toFixed(2)}${o.converted ? " (FX)" : ""}</a>` : "—");
    els.multiCountryTbody.innerHTML = rows
      .map(
        (row, idx) => `<tr>
        <td class="mono">${idx + 1}</td>
        <td><strong>${escapeHtml(row.title)}</strong><br/><span style="color:#52525b;">${escapeHtml(row.author)}</span></td>
        <td class="mono">${escapeHtml(row.isbn || "n/a")}</td>
        <td class="mono">${fmt(row.US?.replacement_cost, "$")}</td>
        <td class="mono">${fmt(row.US?.used_value, "$")}</td>
        <td class="mono">${fmt(row.GB?.replacement_cost, "£")}</td>
        <td class="mono">${fmt(row.GB?.used_value, "£")}</td>
      </tr>`
      )
      .join("");
  } catch (_) {}
}

function renderPassBarReport(scores) {
  if (!els.passBarResults) return;
  els.passBarResults.innerHTML = Object.entries(scores)
    .map(
      ([k, v]) => `<div class="pass-card ${v.pass ? "pass" : "fail"}">
      <div class="mono" style="font-weight:600;text-transform:uppercase;">${escapeHtml(k.replaceAll("_", " "))} · ${v.pass ? "PASS" : "CHECK"}</div>
      <div class="mono" style="margin-top:4px;">${escapeHtml(v.value)}</div>
    </div>`
    )
    .join("");
}

// ---------- Downloads (Browser Blob Export ZIP / JSON / HTML) ----------

function triggerDownload(filename, blob) {
  const u = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = u;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(u), 2000);
}

// ---------- Event Wiring ----------

els.micBtn.addEventListener("click", () => startMic().catch((e) => setConnStatus(e.message, "warn")));
els.camBtn.addEventListener("click", () => startCamera().catch((e) => setConnStatus(e.message, "warn")));
els.snapBtn.addEventListener("click", () => captureAndSendFrame(HIRES_FRAME_WIDTH, "keyframe", 0.94));
els.uploadBtn?.addEventListener("click", () => els.mediaUploadInput?.click());
els.mediaUploadInput?.addEventListener("change", (ev) => handleMediaUpload(ev.target.files).catch((e) => setConnStatus(e.message, "warn")));
els.newSweepBtn.addEventListener("click", () => createSession());
els.demoSweepBtn?.addEventListener("click", () => initBrowserSession({ preloadDemo: true }));
els.arucoBtn.addEventListener("click", () => els.arucoDialog.showModal());
els.closeArucoBtn.addEventListener("click", () => els.arucoDialog.close());
els.closeFrameBtn.addEventListener("click", () => els.frameDialog.close());

els.backendBtn?.addEventListener("click", () => {
  if (!els.engineDialog) return;
  els.engineModeSelect.value = engineConfig.mode;
  els.backendUrlInput.value = API_ORIGIN;
  els.ollamaUrlInput.value = engineConfig.ollamaUrl;
  els.visionModelInput.value = engineConfig.visionModel;
  els.byoApiKeyInput.value = engineConfig.apiKey;
  els.gbKeyInput.value = engineConfig.googleBooksKey;
  els.engineDialog.showModal();
});
els.closeEngineBtn?.addEventListener("click", () => els.engineDialog.close());
els.saveEngineBtn?.addEventListener("click", () => {
  engineConfig.mode = els.engineModeSelect.value;
  engineConfig.ollamaUrl = els.ollamaUrlInput.value.trim() || "http://127.0.0.1:11434";
  engineConfig.visionModel = els.visionModelInput.value.trim() || "qwen2.5vl:7b";
  engineConfig.apiKey = els.byoApiKeyInput.value.trim();
  engineConfig.googleBooksKey = els.gbKeyInput.value.trim();
  const nextUrl = els.backendUrlInput.value.trim().replace(/\/+$/, "");
  if (nextUrl) {
    API_ORIGIN = nextUrl;
    WS_ORIGIN = API_ORIGIN.replace(/^http/, "ws");
    try { localStorage.setItem("claim_backend_url", API_ORIGIN); } catch (_) {}
  }
  try {
    localStorage.setItem("claim_engine_mode", engineConfig.mode);
    localStorage.setItem("claim_ollama_url", engineConfig.ollamaUrl);
    localStorage.setItem("claim_vision_model", engineConfig.visionModel);
    if (engineConfig.apiKey) sessionStorage.setItem("claim_byo_api_key", engineConfig.apiKey);
    if (engineConfig.googleBooksKey) sessionStorage.setItem("claim_gb_key", engineConfig.googleBooksKey);
  } catch (_) {}
  els.engineDialog.close();
  createSession().catch(() => initBrowserSession({ preloadDemo: true }));
});

els.localeSelect.addEventListener("change", async () => {
  const [country, currency] = els.localeSelect.value.split(":");
  if (!isBackendMode()) {
    await applyLocaleChangeBrowser();
    return;
  }
  if (liveSocket && liveSocket.readyState === WebSocket.OPEN) {
    liveSocket.send(JSON.stringify({ type: "locale", country, currency }));
  } else if (sessionId) {
    const res = await api(`/api/sessions/${sessionId}/override`, {
      method: "POST",
      body: JSON.stringify({ action: "set_locale", target: country, value: currency }),
    });
    renderState(res.state);
  }
});

els.applyWidthBtn.addEventListener("click", async () => {
  const val = els.shelfWidthInput.value.trim();
  if (!val || !sessionId) return;
  if (!isBackendMode()) {
    await handleVoiceOverrideBrowser(`This bookcase width is ${val}`);
    return;
  }
  const res = await api(`/api/sessions/${sessionId}/override`, {
    method: "POST",
    body: JSON.stringify({ action: "set_shelf_width_cm", target: "shelf_1", value: val }),
  });
  renderState(res.state);
});

els.confirmPrintBtn.addEventListener("click", async () => {
  if (!sessionId) return;
  if (!isBackendMode()) {
    await handleVoiceOverrideBrowser("That portrait is a print");
    return;
  }
  const res = await api(`/api/sessions/${sessionId}/override`, {
    method: "POST",
    body: JSON.stringify({ action: "confirm_print", target: "all", value: "print" }),
  });
  renderState(res.state);
});

els.markFirstEdBtn.addEventListener("click", async () => {
  const txt = prompt("Enter book title or shelf to flag as First Edition:");
  if (!txt || !sessionId) return;
  if (!isBackendMode()) {
    await handleVoiceOverrideBrowser(`Mark ${txt} as first edition`);
    return;
  }
  const res = await api(`/api/sessions/${sessionId}/override`, {
    method: "POST",
    body: JSON.stringify({ action: "mark_first_edition", target: txt, value: "First Edition" }),
  });
  renderState(res.state);
});

els.finalizeBtn.addEventListener("click", async () => {
  if (!sessionId) return;
  els.finalizeBtn.disabled = true;
  els.finalizeBtn.textContent = "Finalizing...";
  try {
    if (!isBackendMode()) {
      await handleVoiceOverrideBrowser("Stop sweep and finalize packet");
    } else {
      const res = await api(`/api/sessions/${sessionId}/finalize`, { method: "POST" });
      renderState(res.state);
      setConnStatus("Packet Ready", "ok");
    }
  } finally {
    els.finalizeBtn.disabled = false;
    els.finalizeBtn.textContent = "Finalize Packet";
  }
});

els.exportJsonBtn?.addEventListener("click", async () => {
  if (!state?.packet) return;
  if (isBackendMode() && sessionId) {
    const pkt = await api(`/api/sessions/${sessionId}/packet.json`);
    triggerDownload(`claim_packet_${sessionId}.json`, new Blob([JSON.stringify(pkt, null, 2)], { type: "application/json" }));
    return;
  }
  const eng = E();
  const contract = eng ? eng.exportContractJson(state.packet) : state.packet;
  triggerDownload(`claim_packet_${sessionId || "web"}.json`, new Blob([JSON.stringify(contract, null, 2)], { type: "application/json" }));
});

els.exportZipLink.addEventListener("click", (ev) => {
  if (isBackendMode()) return;
  ev.preventDefault();
  const eng = E();
  if (!eng || !state?.packet) return;
  const contract = eng.exportContractJson(state.packet);
  const reportHtml = eng.renderRisdHtmlReport(state.packet, browserFrames);
  const files = [
    { name: "claim_packet.json", data: JSON.stringify(contract, null, 2) },
    { name: "claim_report.html", data: reportHtml },
    ...Object.entries(browserFrames).map(([name, url]) => ({ name, data: eng.dataUrlToUint8(url) })),
  ];
  const zipBytes = eng.buildZipUint8Array(files);
  triggerDownload(`claim_packet_${sessionId || "web"}.zip`, new Blob([zipBytes], { type: "application/zip" }));
});

els.exportHtmlLink.addEventListener("click", (ev) => {
  if (isBackendMode()) return;
  ev.preventDefault();
  const eng = E();
  if (!eng || !state?.packet) return;
  const htmlStr = eng.renderRisdHtmlReport(state.packet, browserFrames);
  const u = URL.createObjectURL(new Blob([htmlStr], { type: "text/html" }));
  window.open(u, "_blank");
});

els.textForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const txt = els.textInput.value.trim();
  if (!txt) return;
  els.textInput.value = "";
  stopPlayback();
  if (!isBackendMode()) {
    await handleVoiceOverrideBrowser(txt);
    return;
  }
  await connectLive();
  liveSocket.send(JSON.stringify({ type: "text", text: txt, id: crypto.randomUUID() }));
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    ["books", "items", "room", "dossier"].forEach((k) => {
      const panel = document.querySelector(`#panel-${k}`);
      if (panel) panel.hidden = k !== target;
    });
  });
});

document.addEventListener("click", (ev) => {
  const btn = ev.target.closest?.(".frame-open-btn");
  if (btn?.dataset?.frame) window.openFrameModal(btn.dataset.frame);
});

els.scoreDemoGtBtn?.addEventListener("click", () => {
  const eng = E();
  if (!eng || !state?.packet) return;
  const sampleGt = {
    true_book_count: 4,
    legible_titles: ["Interaction of Color", "The Elements of Typographic Style", "Dune"],
    all_titles: ["Interaction of Color", "The Elements of Typographic Style", "Dune"],
    spine_dimensions_sample: [
      { title: "Interaction of Color", height_cm: 22.8 },
      { title: "The Elements of Typographic Style", height_cm: 22.9 },
      { title: "Dune", height_cm: 17.5 },
    ],
    book_prices_sample: [
      { title: "Interaction of Color", replacement_cost: 24.0 },
      { title: "The Elements of Typographic Style", replacement_cost: 29.95 },
      { title: "Dune", replacement_cost: 10.99 },
    ],
    non_book_items: [{ category: "shelving" }, { category: "portrait_art" }],
    floor_area_m2: 14.28,
    wall_area_m2: 41.04,
  };
  renderPassBarReport(eng.scoreGroundTruthPacket(state.packet, sampleGt));
});

els.gtFileInput?.addEventListener("change", async (ev) => {
  const f = ev.target.files?.[0];
  const eng = E();
  if (!f || !eng || !state?.packet) return;
  const gt = JSON.parse(await f.text());
  renderPassBarReport(eng.scoreGroundTruthPacket(state.packet, gt));
});

loadMultiCountryDossier();

createSession({ preloadDemo: IS_STATIC_PAGES }).catch(() => {
  engineConfig.mode = "browser";
  initBrowserSession({ preloadDemo: true });
});
