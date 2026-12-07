// Controlled browser VM tests for app/static/app.js
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");

const engineSrc = fs.readFileSync(path.join(__dirname, "../app/static/browser_engine.js"), "utf8");
const src = fs
  .readFileSync(path.join(__dirname, "../app/static/app.js"), "utf8")
  .replace(/\nloadMultiCountryDossier[\s\S]*$/, "\n");

function makeEnv() {
  const elements = new Map();
  const sockets = [];
  const sources = [];
  const el = (id) => ({
    id,
    textContent: "",
    innerHTML: "",
    value: "US:USD",
    href: "",
    hidden: false,
    disabled: false,
    className: "",
    dataset: {},
    classList: { add() {}, remove() {} },
    querySelector() { return el("child"); },
    addEventListener() {},
    showModal() {},
    close() {},
  });
  class WS {
    static OPEN = 1;
    constructor(url) {
      this.url = url;
      this.readyState = 0;
      this.sent = [];
      sockets.push(this);
      setImmediate(() => {
        this.readyState = 1;
        this.onmessage?.({ data: JSON.stringify({ type: "ready", session_id: "swp_1" }) });
      });
    }
    send(msg) { this.sent.push(JSON.parse(msg)); }
    close() { this.readyState = 3; this.onclose?.(); }
  }
  class Audio {
    constructor() { this.currentTime = 5; this.destination = {}; }
    async resume() {}
    createBuffer(c, n, r) { return { duration: n / r, getChannelData() { return new Float32Array(n); } }; }
    createBufferSource() {
      const s = { stopped: false, connect() {}, start() {}, stop() { this.stopped = true; } };
      sources.push(s);
      return s;
    }
  }
  const ctx = vm.createContext({
    console,
    crypto,
    TextEncoder,
    Buffer,
    prompt: () => null,
    document: {
      querySelector(q) { if (!elements.has(q)) elements.set(q, el(q)); return elements.get(q); },
      querySelectorAll() { return []; },
      addEventListener() {},
    },
    window: {
      location: { protocol: "http:", origin: "http://127.0.0.1:4177" },
      AudioContext: Audio,
      addEventListener() {},
    },
    navigator: { userAgent: "NodeTest" },
    WebSocket: WS,
    AudioContext: Audio,
    fetch: async () => ({
      ok: true,
      json: async () => ({
        session_id: "swp_1",
        has_api_key: true,
        state: { session_id: "swp_1", country: "US", currency: "USD", packet: { sweep: { currency: "USD" }, books: [], items: [], totals: {}, room: {}, review_queue: [] }, transcript: [], tool_activity: [] },
      }),
    }),
    setTimeout,
    clearTimeout,
    setInterval: () => 1,
    clearInterval: () => {},
    atob: (s) => Buffer.from(s, "base64").toString("binary"),
    btoa: (s) => Buffer.from(s, "binary").toString("base64"),
  });
  vm.runInContext(engineSrc, ctx);
  vm.runInContext(src, ctx);
  return { ctx, elements, sockets, sources, run: (code) => vm.runInContext(code, ctx) };
}

(async () => {
  const e = makeEnv();
  await e.run("createSession()");
  assert.equal(e.run("sessionId"), "swp_1");

  await e.run("connectLive()");
  e.run('playPcm24(btoa("\\0\\0".repeat(24000)))');
  e.sockets[0].onmessage({ data: JSON.stringify({ type: "interrupted" }) });
  assert.equal(e.sources[0].stopped, true);

  e.run(`renderState({
    session_id: "swp_1",
    currency: "GBP",
    calibration: { scale_method: "aruco_marker:10cm" },
    packet: {
      sweep: { currency: "GBP" },
      totals: { book_count: 1, books_identified: 1, shelf_run_m: 0.03, books_replacement_cost: 15.5, books_used_value: 7.2, items_replacement_cost_low: 0, items_replacement_cost_high: 0, excluded_from_totals: 0 },
      books: [{ id: "book_001", shelf: "shelf_1", position: 1, status: "identified", title: "Dune", author: "Frank Herbert", spine_height_cm: 21, spine_thickness_cm: 3, id_confidence: 0.92, frame_ref: "frames/f1.jpg", replacement_cost: { amount: 15.5, source: "Waterstones", url: "https://waterstones.com/dune" }, used_value: { amount: 7.2, source: "WOB", url: "https://wob.com/dune" } }],
      items: [],
      room: { length_m: 4, width_m: 3, height_m: 2.7, floor_area_m2: 12, wall_area_m2: 37.8, shelved_wall_area_m2: 2.1, shape_type: "rectangle", confidence: 0.9 },
      review_queue: []
    },
    transcript: [],
    tool_activity: []
  })`);
  assert(e.elements.get("#booksTbody").innerHTML.includes("Waterstones"));
  assert(e.elements.get("#totRepl").textContent.includes("£15.50"));

  // Browser Standalone Engine regressions (Walkthrough, Overrides, ZIP archive & Pass-Bar Scorer)
  e.run("engineConfig.mode = 'browser'; initBrowserSession({ preloadDemo: true });");
  assert.equal(e.run("sessionId"), "demo_walkthrough");
  assert.equal(e.run("state.packet.totals.book_count"), 4);
  assert.equal(e.run("state.packet.totals.books_identified"), 3);
  assert.equal(e.run("state.packet.totals.books_unidentified"), 1);

  await e.run("handleVoiceOverrideBrowser('That portrait is a print')");
  assert.equal(e.run("state.packet.items.find(i => i.id === 'item_002').status"), "range");

  await e.run("handleVoiceOverrideBrowser('Mark Dune as first edition')");
  assert.equal(e.run("state.packet.books.find(b => b.id === 'book_003').status"), "needs_appraisal");

  const zipMagic = e.run(`(() => {
    const z = RISDBrowserEngine.buildZipUint8Array([{ name: "claim_packet.json", data: JSON.stringify(RISDBrowserEngine.exportContractJson(state.packet)) }]);
    return [z[0], z[1], z[2], z[3]].join(",");
  })()`);
  assert.equal(zipMagic, "80,75,3,4");

  const passCount = e.run(`(() => {
    const sc = RISDBrowserEngine.scoreGroundTruthPacket(state.packet, {
      true_book_count: 4,
      legible_titles: ["Interaction of Color", "The Elements of Typographic Style"],
      non_book_items: [{ category: "shelving" }, { category: "portrait_art" }],
      floor_area_m2: 14.28,
      wall_area_m2: 41.04
    });
    return sc.book_count.pass && sc.non_book_items.pass && sc.floor_area.pass;
  })()`);
  assert.equal(passCount, true);

  console.log("PASS RISD client regression tests");
})();
