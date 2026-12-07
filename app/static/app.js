/* RISD Library Contents Claim Studio — Live Voice, Dual-Res Camera, IMU & Archival Ledger */

const IS_STATIC_PAGES = window.location.hostname?.endsWith("github.io") || window.location.protocol === "file:";
const SAVED_BACKEND = typeof localStorage !== "undefined" ? localStorage.getItem("claim_backend_url") : null;
let API_ORIGIN = IS_STATIC_PAGES ? (SAVED_BACKEND || "http://127.0.0.1:4177") : window.location.origin;
let WS_ORIGIN = API_ORIGIN.replace(/^http/, "ws");
const LIVE_FRAME_WIDTH = 768;
const HIRES_FRAME_WIDTH = 1600;
const LIVE_INTERVAL_MS = 1000;
const HIRES_INTERVAL_MS = 2500;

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
  newSweepBtn: document.querySelector("#newSweepBtn"),
  finalizeBtn: document.querySelector("#finalizeBtn"),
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
  const res = await fetch(`${API_ORIGIN}${path}`, {
    credentials: "include",
    ...options,
    headers,
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
  return payload;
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
  if (!text || !window.speechSynthesis) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.02;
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

  els.exportZipLink.href = sessionId ? `${API_ORIGIN}/api/sessions/${sessionId}/packet` : "#";
  els.exportHtmlLink.href = sessionId ? `${API_ORIGIN}/api/sessions/${sessionId}/report.html` : "#";

  // Totals
  els.tabBookCount.textContent = String(totals.book_count ?? books.length);
  els.tabItemCount.textContent = String(items.length);
  document.querySelector("#totBooks").textContent = `${totals.book_count || 0} (${totals.books_identified || 0} ID)`;
  document.querySelector("#totRun").textContent = `${(totals.shelf_run_m || 0).toFixed(2)} m`;
  document.querySelector("#totRepl").textContent = `${cSym}${(totals.books_replacement_cost || 0).toFixed(2)}`;
  document.querySelector("#totUsed").textContent = `${cSym}${(totals.books_used_value || 0).toFixed(2)}`;
  document.querySelector("#totItems").textContent = `${cSym}${(totals.items_replacement_cost_low || 0).toFixed(0)}–${cSym}${(totals.items_replacement_cost_high || 0).toFixed(0)}`;
  document.querySelector("#totExcl").textContent = String(totals.excluded_from_totals || 0);

  // Books table
  els.booksTbody.innerHTML = books.length
    ? books
        .map((b) => {
          const repl = b.replacement_cost?.amount
            ? `<strong>${cSym}${b.replacement_cost.amount.toFixed(2)}</strong><br/><a href="${escapeHtml(b.replacement_cost.url)}" target="_blank">${escapeHtml(b.replacement_cost.source)}</a>`
            : "—";
          const used = b.used_value?.amount
            ? `<strong>${cSym}${b.used_value.amount.toFixed(2)}</strong><br/><a href="${escapeHtml(b.used_value.url)}" target="_blank">${escapeHtml(b.used_value.source)}</a>`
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
    : `<tr><td colspan="7" class="mono" style="color:#52525b;">No spines logged yet. Pan slowly across a shelf.</td></tr>`;

  // Items table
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

  // Room geometry & SVG floorplan
  document.querySelector("#rmLW").textContent = room.length_m ? `${room.length_m.toFixed(2)}m × ${room.width_m.toFixed(2)}m` : "—";
  document.querySelector("#rmH").textContent = room.height_m ? `${room.height_m.toFixed(2)} m` : "—";
  document.querySelector("#rmFloor").textContent = room.floor_area_m2 ? `${room.floor_area_m2.toFixed(2)} m² (${(room.floor_area_sqft || 0).toFixed(0)} ft²)` : "—";
  document.querySelector("#rmWall").textContent = room.wall_area_m2 ? `${room.wall_area_m2.toFixed(2)} m² (${(room.wall_area_sqft || 0).toFixed(0)} ft²)` : "—";
  document.querySelector("#rmShelved").textContent = `${(room.shelved_wall_area_m2 || 0).toFixed(2)} m²`;
  document.querySelector("#rmShape").textContent = `${room.shape_type || "—"} (${(room.confidence || 0).toFixed(2)})`;
  document.querySelector("#rmHandling").textContent = room.shape_handling || "";
  document.querySelector("#floorplanBox").innerHTML = room.svg_floorplan || "";

  // Transcript
  els.transcriptBox.innerHTML = (state.transcript || [])
    .map((t) => {
      const cls = t.speaker === "Agent" ? "agent" : t.speaker === "System" ? "system" : "claimant";
      const lbl = t.speaker === "Agent" ? "AI" : t.speaker === "System" ? "!" : "YOU";
      return `<div class="turn ${cls}"><span class="tag">${lbl}</span><p>${escapeHtml(t.text)}</p></div>`;
    })
    .join("");
  els.transcriptBox.scrollTop = els.transcriptBox.scrollHeight;

  // Review queue
  els.rqCount.textContent = String(rq.length);
  els.reviewBox.innerHTML = rq.length
    ? rq
        .slice(0, 40)
        .map((r) => `<div class="review-item"><strong class="mono">${escapeHtml(r.ref_id)}</strong>: ${escapeHtml(r.reason)}</div>`)
        .join("")
    : `<div class="mono" style="font-size:11px;color:#52525b;">No flagged items yet.</div>`;

  // Agent feed
  const feed = [...(state.tool_activity || [])].slice(-8).reverse();
  els.agentFeed.innerHTML = feed.length
    ? feed
        .map(
          (f) =>
            `<li><span><span class="dot ${escapeHtml(f.phase || "running")}"></span>${escapeHtml(f.headline || f.name)}</span><span>${f.duration_ms ? `${f.duration_ms}ms` : ""}</span></li>`
        )
        .join("")
    : `<li><span style="color:#a1a1aa;">Idle — calibration, OCR, catalog, geometry &amp; pricing stand by.</span></li>`;
}

window.openFrameModal = (frameRef) => {
  if (!sessionId || !frameRef) return;
  const fname = frameRef.split("/").pop();
  els.frameModalTitle.textContent = frameRef;
  els.frameModalImg.src = `${API_ORIGIN}/api/sessions/${sessionId}/frames/${encodeURIComponent(fname)}`;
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

async function createSession() {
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

function loadStaticPagesPreview() {
  setConnStatus("Pages Preview · Click Backend", "warn");
  const sampleSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 320"><rect width="460" height="320" fill="#F7F6F2" stroke="#D8D6CF"/><polygon points="50,50 410,50 410,270 50,270" fill="#FFFFFF" stroke="#0B0B0C" stroke-width="2.5"/><rect x="64" y="52" width="130" height="24" fill="#2454FF" fill-opacity="0.18" stroke="#2454FF" stroke-width="1.5"/><text x="70" y="68" font-family="IBM Plex Mono, monospace" font-size="9" fill="#2454FF">S1 · SHELF RUN</text><text x="230" y="28" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="11" fill="#0B0B0C">SAMPLE PLAN · 4.20m × 3.40m · CEIL 2.70m</text></svg>`;
  renderState({
    session_id: "pages_preview",
    currency: "USD",
    calibration: { scale_method: "aruco_marker:10cm (sample)" },
    keyframes_count: 14,
    keyframes_processed: 14,
    transcript: [
      { id: "p1", speaker: "Agent", text: "GitHub Pages static preview loaded. Start your local FastAPI/Ollama server (127.0.0.1:4177) or click 'Backend' to connect live voice & camera." },
    ],
    tool_activity: [{ id: "t1", name: "preview", phase: "done", headline: "Static sample packet displayed (start local server for live sweep)" }],
    packet: {
      sweep: { currency: "USD" },
      totals: { book_count: 3, books_identified: 2, books_unidentified: 1, shelf_run_m: 0.088, books_replacement_cost: 53.99, books_used_value: 26.5, items_replacement_cost_low: 89, items_replacement_cost_high: 89, excluded_from_totals: 2 },
      books: [
        { id: "book_001", shelf: "shelf_1", position: 1, status: "identified", title: "Interaction of Color", author: "Josef Albers", edition: "50th Anniversary", spine_height_cm: 22.8, spine_thickness_cm: 2.1, id_confidence: 0.94, frame_ref: "", replacement_cost: { amount: 24.0, source: "Yale University Press (Sample)", url: "https://yalebooks.yale.edu" }, used_value: { amount: 12.5, source: "AbeBooks (Sample)", url: "https://www.abebooks.com" } },
        { id: "book_002", shelf: "shelf_1", position: 2, status: "identified", title: "The Elements of Typographic Style", author: "Robert Bringhurst", edition: "4th Edition", spine_height_cm: 23.0, spine_thickness_cm: 3.1, id_confidence: 0.91, frame_ref: "", replacement_cost: { amount: 29.99, source: "Bookshop.org (Sample)", url: "https://bookshop.org" }, used_value: { amount: 14.0, source: "ThriftBooks (Sample)", url: "https://www.thriftbooks.com" } },
        { id: "book_003", shelf: "shelf_1", position: 3, status: "unidentified", title: "", author: "", spine_height_cm: 21.4, spine_thickness_cm: 3.6, id_confidence: 0.31, frame_ref: "", replacement_cost: {}, used_value: {} },
      ],
      items: [
        { id: "item_001", category: "shelving", status: "priced", description: "5-tier birch bookcase", brand_model: "IKEA Billy", material: "Birch veneer", dimensions_cm: { w: 80, h: 202, d: 28 }, replacement_cost: { low: 89, high: 89, source: "IKEA (Sample)", url: "https://www.ikea.com" }, frame_ref: "" },
        { id: "item_002", category: "portrait_art", status: "needs_appraisal", description: "Framed charcoal portrait", brand_model: "", material: "Charcoal on rag", dimensions_cm: { w: 45, h: 60, d: 3 }, replacement_cost: {}, frame_ref: "" },
      ],
      room: { length_m: 4.2, width_m: 3.4, height_m: 2.7, floor_area_m2: 14.28, floor_area_sqft: 153.7, wall_area_m2: 41.04, wall_area_sqft: 441.7, shelved_wall_area_m2: 1.62, shape_type: "rectangle", confidence: 0.89, shape_handling: "Sample static preview — connect local Python backend for real room capture.", svg_floorplan: sampleSvg },
      review_queue: [
        { ref_id: "book_003", reason: "Unreadable spine (confidence 0.31); excluded from totals." },
        { ref_id: "item_002", reason: "Artwork/portrait defaults to specialist appraisal unless confirmed print." },
      ],
    },
  });
}

function connectLive() {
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
  audioContext = audioContext || new AudioContext();
  await audioContext.resume();
  await connectLive();

  // For local/open-source models without Whisper STT, use browser Web Speech API
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (serverSttBackend === "browser" && SpeechRec) {
    speechRec = new SpeechRec();
    speechRec.continuous = true;
    speechRec.interimResults = false;
    speechRec.lang = "en-US";
    speechRec.onresult = (ev) => {
      const last = ev.results[ev.results.length - 1];
      const txt = last?.[0]?.transcript?.trim();
      if (txt && liveSocket?.readyState === WebSocket.OPEN) {
        stopPlayback();
        liveSocket.send(JSON.stringify({ type: "text", text: txt, id: crypto.randomUUID() }));
      }
    };
    speechRec.onerror = () => {};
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
  if (!cameraStream || !liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
  if (!els.cameraPreview.videoWidth) return;
  const canvas = msgType === "keyframe" ? els.hiResCanvas : els.liveCanvas;
  const w = Math.min(targetWidth, els.cameraPreview.videoWidth);
  const scale = w / els.cameraPreview.videoWidth;
  canvas.width = w;
  canvas.height = Math.round(els.cameraPreview.videoHeight * scale);
  canvas.getContext("2d").drawImage(els.cameraPreview, 0, 0, canvas.width, canvas.height);
  const dataUrl = canvas.toDataURL("image/jpeg", quality);
  liveSocket.send(
    JSON.stringify({
      type: msgType,
      data: dataUrl.split(",")[1],
      yaw_deg: imuYaw,
      pitch_deg: imuPitch,
    })
  );
}

async function startCamera() {
  if (cameraStream) {
    stopCamera();
    return;
  }
  // Request mobile orientation permission on iOS 13+ if available
  if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
    try { await DeviceOrientationEvent.requestPermission(); } catch (_) {}
  }
  window.addEventListener("deviceorientation", (ev) => {
    if (ev.alpha !== null) imuYaw = ev.alpha;
    if (ev.beta !== null) imuPitch = ev.beta;
  });

  await connectLive();
  cameraStream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: "environment" },
  });
  els.cameraPreview.srcObject = cameraStream;
  els.cameraPlaceholder.hidden = true;
  els.camBtn.classList.add("active");
  els.camBtn.textContent = "Stop Camera";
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

// Event Wiring
els.micBtn.addEventListener("click", () => startMic().catch((e) => setConnStatus(e.message, "warn")));
els.camBtn.addEventListener("click", () => startCamera().catch((e) => setConnStatus(e.message, "warn")));
els.snapBtn.addEventListener("click", () => captureAndSendFrame(HIRES_FRAME_WIDTH, "keyframe", 0.92));
els.newSweepBtn.addEventListener("click", () => createSession());
els.arucoBtn.addEventListener("click", () => els.arucoDialog.showModal());
els.backendBtn?.addEventListener("click", () => {
  const next = prompt("Python FastAPI Backend URL (e.g. http://127.0.0.1:4177 or HTTPS tunnel):", API_ORIGIN);
  if (!next) return;
  API_ORIGIN = next.replace(/\/+$/, "");
  WS_ORIGIN = API_ORIGIN.replace(/^http/, "ws");
  try { localStorage.setItem("claim_backend_url", API_ORIGIN); } catch (_) {}
  createSession().catch(() => loadStaticPagesPreview());
});
els.closeArucoBtn.addEventListener("click", () => els.arucoDialog.close());
els.closeFrameBtn.addEventListener("click", () => els.frameDialog.close());

els.localeSelect.addEventListener("change", async () => {
  const [country, currency] = els.localeSelect.value.split(":");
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
  const res = await api(`/api/sessions/${sessionId}/override`, {
    method: "POST",
    body: JSON.stringify({ action: "set_shelf_width_cm", target: "shelf_1", value: val }),
  });
  renderState(res.state);
});

els.confirmPrintBtn.addEventListener("click", async () => {
  if (!sessionId) return;
  const res = await api(`/api/sessions/${sessionId}/override`, {
    method: "POST",
    body: JSON.stringify({ action: "confirm_print", target: "all", value: "print" }),
  });
  renderState(res.state);
});

els.markFirstEdBtn.addEventListener("click", async () => {
  const txt = prompt("Enter book title or shelf to flag as First Edition:");
  if (!txt || !sessionId) return;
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
    const res = await api(`/api/sessions/${sessionId}/finalize`, { method: "POST" });
    renderState(res.state);
    setConnStatus("Packet Ready", "ok");
  } finally {
    els.finalizeBtn.disabled = false;
    els.finalizeBtn.textContent = "Finalize Packet";
  }
});

els.textForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const txt = els.textInput.value.trim();
  if (!txt) return;
  els.textInput.value = "";
  stopPlayback();
  await connectLive();
  liveSocket.send(JSON.stringify({ type: "text", text: txt, id: crypto.randomUUID() }));
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    ["books", "items", "room"].forEach((k) => {
      document.querySelector(`#panel-${k}`).hidden = k !== target;
    });
  });
});

document.addEventListener("click", (ev) => {
  const btn = ev.target.closest?.(".frame-open-btn");
  if (btn?.dataset?.frame) window.openFrameModal(btn.dataset.frame);
});

createSession().catch((e) => {
  if (IS_STATIC_PAGES) loadStaticPagesPreview();
  else setConnStatus(e.message, "warn");
});
