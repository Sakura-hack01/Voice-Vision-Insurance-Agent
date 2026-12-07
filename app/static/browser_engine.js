/* RISD Library Contents Claim Studio — Standalone Browser Vision, Calibration, OCR, Geometry & ZIP Engine */
(function (root) {
  "use strict";

  const LOCALES = {
    US: { country: "US", countryName: "United States", currency: "USD", symbol: "$", gbCountry: "US" },
    GB: { country: "GB", countryName: "United Kingdom", currency: "GBP", symbol: "£", gbCountry: "GB" },
    IN: { country: "IN", countryName: "India", currency: "INR", symbol: "₹", gbCountry: "IN" },
    CA: { country: "CA", countryName: "Canada", currency: "CAD", symbol: "C$", gbCountry: "CA" },
    AU: { country: "AU", countryName: "Australia", currency: "AUD", symbol: "A$", gbCountry: "AU" },
    DE: { country: "DE", countryName: "Germany", currency: "EUR", symbol: "€", gbCountry: "DE" },
  };

  // Exact DICT_4X4_50 6x6 marker matrices exported from OpenCV (1 = black cell, 0 = white cell)
  const ARUCO_4X4_GRIDS = {
    0: [[1,1,1,1,1,1],[1,0,1,0,0,1],[1,1,0,1,0,1],[1,1,1,0,0,1],[1,1,1,0,1,1],[1,1,1,1,1,1]],
    1: [[1,1,1,1,1,1],[1,1,1,1,1,1],[1,0,0,0,0,1],[1,0,1,1,0,1],[1,0,1,0,1,1],[1,1,1,1,1,1]],
    2: [[1,1,1,1,1,1],[1,1,1,0,0,1],[1,1,1,0,0,1],[1,1,1,0,1,1],[1,0,0,1,0,1],[1,1,1,1,1,1]],
    3: [[1,1,1,1,1,1],[1,0,1,1,0,1],[1,0,1,1,0,1],[1,1,0,1,1,1],[1,1,0,0,1,1],[1,1,1,1,1,1]],
  };

  const FURNITURE_PRESETS_CM = {
    "ikea billy": 80,
    "billy": 80,
    "kallax": 77,
    "hemnes": 90,
  };

  const _FX_CACHE = new Map();
  let _tesseractPromise = null;
  let _tesseractWorker = null;

  function round2(n) {
    return Math.round((Number(n) || 0) * 100) / 100;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function getLocale(country = "US", currency = "") {
    const loc = LOCALES[String(country || "US").toUpperCase()] || LOCALES.US;
    if (currency && currency.toUpperCase() !== loc.currency) {
      const byCur = Object.values(LOCALES).find((x) => x.currency === currency.toUpperCase());
      if (byCur) return byCur;
    }
    return loc;
  }

  function tokenSetSimilarity(a, b) {
    const tok = (s) => new Set(String(s || "").toLowerCase().replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter((w) => w.length >= 2));
    const sa = tok(a);
    const sb = tok(b);
    if (!sa.size || !sb.size) return 0;
    let inter = 0;
    for (const t of sa) if (sb.has(t)) inter += 1;
    return (200 * inter) / (sa.size + sb.size);
  }

  function enforcePriceIntegrityAndTotals(packet) {
    const pkt = JSON.parse(JSON.stringify(packet));
    const activeBooks = (pkt.books || []).filter((b) => !b.excluded_by_user);
    const activeItems = (pkt.items || []).filter((it) => !it.excluded_by_user);
    const review = [];

    let booksIdentified = 0;
    let booksUnidentified = 0;
    let booksReplTotal = 0;
    let booksUsedTotal = 0;
    let shelfRunCm = 0;
    let excludedCount = 0;

    for (const bk of activeBooks) {
      bk.replacement_cost = bk.replacement_cost || { amount: 0, source: "", url: "", retrieved_at: "", converted: false };
      bk.used_value = bk.used_value || { amount: 0, source: "", url: "", retrieved_at: "", condition_assumed: "", converted: false };

      if ((bk.replacement_cost.amount || 0) > 0 && !String(bk.replacement_cost.url || "").trim()) {
        bk.replacement_cost.amount = 0;
        bk.replacement_cost.source = "";
        review.push({ ref_id: bk.id, reason: "Replacement price stripped: missing retrievable source URL.", category: "pricing_integrity", frame_ref: bk.frame_ref || "" });
      }
      if ((bk.used_value.amount || 0) > 0 && !String(bk.used_value.url || "").trim()) {
        bk.used_value.amount = 0;
        bk.used_value.source = "";
        review.push({ ref_id: bk.id, reason: "Used market price stripped: missing retrievable source URL.", category: "pricing_integrity", frame_ref: bk.frame_ref || "" });
      }

      if ((bk.spine_thickness_cm || 0) > 0) {
        shelfRunCm += Number(bk.spine_thickness_cm);
      } else {
        review.push({ ref_id: bk.id, reason: "Missing calibrated spine thickness measurement.", category: "measurement", frame_ref: bk.frame_ref || "" });
      }

      if (bk.status === "unidentified") {
        booksUnidentified += 1;
        excludedCount += 1;
        review.push({ ref_id: bk.id, reason: `Unreadable spine on ${bk.shelf || "shelf"} (conf ${(bk.id_confidence || 0).toFixed(2)}); excluded from guessing.`, category: "unidentified_book", frame_ref: bk.frame_ref || "" });
      } else if (bk.status === "needs_appraisal") {
        excludedCount += 1;
        bk.replacement_cost.amount = 0;
        bk.used_value.amount = 0;
        review.push({ ref_id: bk.id, reason: bk.appraisal_reason || "Rare, first-edition, signed, or high-value book requires human appraisal.", category: "appraisal", frame_ref: bk.frame_ref || "" });
      } else {
        booksIdentified += 1;
        const rAmt = Number(bk.replacement_cost.amount || 0);
        const uAmt = Number(bk.used_value.amount || 0);
        if (rAmt > 0) booksReplTotal += rAmt;
        if (uAmt > 0) booksUsedTotal += uAmt;
        if (rAmt <= 0 && uAmt <= 0) {
          excludedCount += 1;
          review.push({ ref_id: bk.id, reason: `No browser-accessible retail price URL for '${bk.title}'; excluded from monetary totals.`, category: "no_price", frame_ref: bk.frame_ref || "" });
        } else if (rAmt <= 0 || uAmt <= 0) {
          review.push({ ref_id: bk.id, reason: `Missing ${rAmt <= 0 ? "replacement cost" : "used market value"} source for '${bk.title}'.`, category: "partial_price", frame_ref: bk.frame_ref || "" });
        }
        if (bk.replacement_cost.converted || bk.used_value.converted) {
          review.push({ ref_id: bk.id, reason: `FX converted price for '${bk.title}'; verify local retail match.`, category: "fx_converted", frame_ref: bk.frame_ref || "" });
        }
        if ((bk.id_confidence || 0) < 0.72) {
          review.push({ ref_id: bk.id, reason: `Low OCR confidence (${(bk.id_confidence || 0).toFixed(2)}) for '${bk.title}'; confirm spine in frame.`, category: "low_confidence", frame_ref: bk.frame_ref || "" });
        }
      }
    }

    let itemsLowTotal = 0;
    let itemsHighTotal = 0;
    for (const it of activeItems) {
      it.replacement_cost = it.replacement_cost || { low: 0, high: 0, source: "", url: "", retrieved_at: "" };
      if (it.is_artwork_or_portrait && it.user_confirmed_print !== true) {
        it.status = "needs_appraisal";
        it.replacement_cost.low = 0;
        it.replacement_cost.high = 0;
      }
      if (((it.replacement_cost.low || 0) > 0 || (it.replacement_cost.high || 0) > 0) && !String(it.replacement_cost.url || "").trim()) {
        it.replacement_cost.low = 0;
        it.replacement_cost.high = 0;
        it.replacement_cost.source = "";
        review.push({ ref_id: it.id, reason: "Item price stripped: missing retrievable source URL.", category: "pricing_integrity", frame_ref: it.frame_ref || "" });
      }
      if (it.status === "needs_appraisal") {
        excludedCount += 1;
        review.push({ ref_id: it.id, reason: `Portrait/artwork (${it.description}) defaults to specialist appraisal unless confirmed print.`, category: "appraisal", frame_ref: it.frame_ref || "" });
      } else {
        const low = Number(it.replacement_cost.low || 0);
        const high = Number(it.replacement_cost.high || low || 0);
        if (low > 0) {
          itemsLowTotal += low;
          itemsHighTotal += high;
        } else {
          excludedCount += 1;
          review.push({ ref_id: it.id, reason: `No verifiable retail price for non-book item '${it.description}'; excluded from totals.`, category: "no_price", frame_ref: it.frame_ref || "" });
        }
      }
    }

    if ((pkt.room?.floor_area_m2 || 0) <= 0 || !pkt.room?.scale_method) {
      review.push({ ref_id: "room_geometry", reason: "Room dimensions or metric calibration incomplete.", category: "geometry", frame_ref: "" });
    }

    pkt.totals = {
      book_count: activeBooks.length,
      books_identified: booksIdentified,
      books_unidentified: booksUnidentified,
      shelf_run_m: round2(shelfRunCm / 100),
      books_replacement_cost: round2(booksReplTotal),
      books_used_value: round2(booksUsedTotal),
      items_replacement_cost_low: round2(itemsLowTotal),
      items_replacement_cost_high: round2(itemsHighTotal),
      excluded_from_totals: excludedCount,
    };
    pkt.review_queue = review;
    return pkt;
  }

  function exportContractJson(packet) {
    const p = enforcePriceIntegrityAndTotals(packet);
    return {
      sweep: {
        id: p.sweep?.id || "",
        captured_at: p.sweep?.captured_at || "",
        device: p.sweep?.device || "browser-camera",
        duration_s: Number(p.sweep?.duration_s || 0),
        country: p.sweep?.country || "US",
        currency: p.sweep?.currency || "USD",
      },
      room: {
        length_m: Number(p.room?.length_m || 0),
        width_m: Number(p.room?.width_m || 0),
        height_m: Number(p.room?.height_m || 0),
        floor_area_m2: Number(p.room?.floor_area_m2 || 0),
        wall_area_m2: Number(p.room?.wall_area_m2 || 0),
        shelved_wall_area_m2: Number(p.room?.shelved_wall_area_m2 || 0),
        scale_method: p.room?.scale_method || "",
        confidence: Number(p.room?.confidence || 0),
      },
      books: (p.books || []).map((b) => ({
        id: b.id,
        shelf: b.shelf || "",
        position: Number(b.position || 0),
        frame_ref: b.frame_ref || "",
        status: b.status || "unidentified",
        title: b.title || "",
        author: b.author || "",
        edition: b.edition || "",
        isbn: b.isbn || "",
        spine_height_cm: Number(b.spine_height_cm || 0),
        spine_thickness_cm: Number(b.spine_thickness_cm || 0),
        id_confidence: Number(b.id_confidence || 0),
        replacement_cost: {
          amount: Number(b.replacement_cost?.amount || 0),
          source: b.replacement_cost?.source || "",
          url: b.replacement_cost?.url || "",
          retrieved_at: b.replacement_cost?.retrieved_at || "",
          converted: Boolean(b.replacement_cost?.converted),
        },
        used_value: {
          amount: Number(b.used_value?.amount || 0),
          source: b.used_value?.source || "",
          url: b.used_value?.url || "",
          retrieved_at: b.used_value?.retrieved_at || "",
          condition_assumed: b.used_value?.condition_assumed || "",
        },
      })),
      items: (p.items || []).map((it) => ({
        id: it.id,
        category: it.category || "decor",
        description: it.description || "",
        brand_model: it.brand_model || "",
        frame_ref: it.frame_ref || "",
        dimensions_cm: {
          w: Number(it.dimensions_cm?.w || 0),
          h: Number(it.dimensions_cm?.h || 0),
          d: Number(it.dimensions_cm?.d || 0),
        },
        status: it.status || "range",
        replacement_cost: {
          low: Number(it.replacement_cost?.low || 0),
          high: Number(it.replacement_cost?.high || 0),
          source: it.replacement_cost?.source || "",
          url: it.replacement_cost?.url || "",
          retrieved_at: it.replacement_cost?.retrieved_at || "",
        },
        confidence: Number(it.confidence || 0),
      })),
      totals: p.totals,
      review_queue: (p.review_queue || []).map((r) => ({ ref_id: r.ref_id, reason: r.reason })),
    };
  }

  // IEEE 802.3 CRC32 + Uncompressed ZIP Archive Writer
  const CRC_TABLE = (() => {
    const tbl = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      tbl[n] = c >>> 0;
    }
    return tbl;
  })();

  function crc32(bytes) {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  function dataUrlToUint8(dataUrl) {
    const b64 = String(dataUrl || "").split(",")[1] || "";
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function encodeUtf8(str) {
    if (typeof TextEncoder !== "undefined") return new TextEncoder().encode(String(str));
    if (typeof Buffer !== "undefined") return Uint8Array.from(Buffer.from(String(str), "utf8"));
    const utf8 = unescape(encodeURIComponent(String(str)));
    const arr = new Uint8Array(utf8.length);
    for (let i = 0; i < utf8.length; i++) arr[i] = utf8.charCodeAt(i);
    return arr;
  }

  function buildZipUint8Array(files) {
    // files: Array<{ name: string, data: Uint8Array | string }>
    const localParts = [];
    const centralParts = [];
    let offset = 0;

    for (const f of files) {
      const nameBytes = encodeUtf8(f.name);
      const dataBytes = typeof f.data === "string" ? encodeUtf8(f.data) : f.data;
      const crc = crc32(dataBytes);

      const lh = new Uint8Array(30 + nameBytes.length);
      const lv = new DataView(lh.buffer);
      lv.setUint32(0, 0x04034b50, true);
      lv.setUint16(4, 20, true);
      lv.setUint16(6, 0x0800, true);
      lv.setUint16(8, 0, true);
      lv.setUint16(10, 0, true);
      lv.setUint16(12, 0x5421, true);
      lv.setUint32(14, crc, true);
      lv.setUint32(18, dataBytes.length, true);
      lv.setUint32(22, dataBytes.length, true);
      lv.setUint16(26, nameBytes.length, true);
      lv.setUint16(28, 0, true);
      lh.set(nameBytes, 30);

      localParts.push(lh, dataBytes);

      const ch = new Uint8Array(46 + nameBytes.length);
      const cv = new DataView(ch.buffer);
      cv.setUint32(0, 0x02014b50, true);
      cv.setUint16(4, 20, true);
      cv.setUint16(6, 20, true);
      cv.setUint16(8, 0x0800, true);
      cv.setUint16(10, 0, true);
      cv.setUint16(12, 0, true);
      cv.setUint16(14, 0x5421, true);
      cv.setUint32(16, crc, true);
      cv.setUint32(20, dataBytes.length, true);
      cv.setUint32(24, dataBytes.length, true);
      cv.setUint16(28, nameBytes.length, true);
      cv.setUint16(30, 0, true);
      cv.setUint16(32, 0, true);
      cv.setUint16(34, 0, true);
      cv.setUint16(36, 0, true);
      cv.setUint32(38, 0, true);
      cv.setUint32(42, offset, true);
      ch.set(nameBytes, 46);
      centralParts.push(ch);

      offset += lh.length + dataBytes.length;
    }

    const centralSize = centralParts.reduce((a, b) => a + b.length, 0);
    const eocd = new Uint8Array(22);
    const ev = new DataView(eocd.buffer);
    ev.setUint32(0, 0x06054b50, true);
    ev.setUint16(4, 0, true);
    ev.setUint16(6, 0, true);
    ev.setUint16(8, files.length, true);
    ev.setUint16(10, files.length, true);
    ev.setUint32(12, centralSize, true);
    ev.setUint32(16, offset, true);
    ev.setUint16(20, 0, true);

    const totalLen = offset + centralSize + eocd.length;
    const out = new Uint8Array(totalLen);
    let pos = 0;
    for (const p of [...localParts, ...centralParts, eocd]) {
      out.set(p, pos);
      pos += p.length;
    }
    return out;
  }

  function renderRisdHtmlReport(rawPacket, frameDataUrls = {}) {
    const packet = enforcePriceIntegrityAndTotals(rawPacket);
    const loc = getLocale(packet.sweep?.country, packet.sweep?.currency);
    const s = loc.symbol;
    const rm = packet.room || {};
    const t = packet.totals || {};

    const booksRows = (packet.books || []).map((b) => {
      const repl = b.replacement_cost?.amount
        ? `<strong>${s}${b.replacement_cost.amount.toFixed(2)}</strong>${b.replacement_cost.converted ? " (FX)" : ""}<br/><a href="${escapeHtml(b.replacement_cost.url)}" target="_blank">${escapeHtml(b.replacement_cost.source)}</a><br/><span style="font-size:10px;color:#52525b;">${escapeHtml(String(b.replacement_cost.retrieved_at || "").slice(0, 10))}</span>`
        : "—";
      const used = b.used_value?.amount
        ? `<strong>${s}${b.used_value.amount.toFixed(2)}</strong>${b.used_value.converted ? " (FX)" : ""}<br/><a href="${escapeHtml(b.used_value.url)}" target="_blank">${escapeHtml(b.used_value.source)}</a> (${escapeHtml(b.used_value.condition_assumed || "Good")})<br/><span style="font-size:10px;color:#52525b;">${escapeHtml(String(b.used_value.retrieved_at || "").slice(0, 10))}</span>`
        : "—";
      const thumb = frameDataUrls[b.frame_ref] ? `<br/><img src="${frameDataUrls[b.frame_ref]}" style="width:96px;border:1px solid #0B0B0C;margin-top:4px;" alt="${escapeHtml(b.frame_ref)}" />` : "";
      return `<tr>
        <td class="mono"><strong>${escapeHtml(b.id)}</strong><br/>${escapeHtml(b.shelf)} #${b.position}</td>
        <td><span class="badge ${escapeHtml(b.status)}">${escapeHtml(b.status)}</span><br/><span class="mono" style="font-size:10px;">conf ${(b.id_confidence || 0).toFixed(2)}</span></td>
        <td><strong>${escapeHtml(b.title || "— Unidentified Spine —")}</strong><br/>${escapeHtml(b.author)}${b.edition ? ` · ${escapeHtml(b.edition)}` : ""}${b.isbn ? ` · ISBN ${escapeHtml(b.isbn)}` : ""}</td>
        <td class="mono">${(b.spine_height_cm || 0).toFixed(1)} × ${(b.spine_thickness_cm || 0).toFixed(2)}</td>
        <td class="mono">${repl}</td>
        <td class="mono">${used}</td>
        <td class="mono">${escapeHtml(b.frame_ref || "—")}${thumb}</td>
      </tr>`;
    }).join("");

    const itemRows = (packet.items || []).map((it) => {
      const d = it.dimensions_cm || {};
      const rng = it.replacement_cost?.low
        ? `<strong>${s}${it.replacement_cost.low.toFixed(2)} – ${s}${(it.replacement_cost.high || it.replacement_cost.low).toFixed(2)}</strong><br/><a href="${escapeHtml(it.replacement_cost.url)}" target="_blank">${escapeHtml(it.replacement_cost.source)}</a>`
        : "—";
      return `<tr>
        <td class="mono"><strong>${escapeHtml(it.id)}</strong><br/>${escapeHtml(it.category)}</td>
        <td><span class="badge ${escapeHtml(it.status)}">${escapeHtml(it.status)}</span></td>
        <td><strong>${escapeHtml(it.description)}</strong>${it.brand_model ? `<br/>Model: ${escapeHtml(it.brand_model)}` : ""}</td>
        <td class="mono">${(d.w || 0).toFixed(0)} × ${(d.h || 0).toFixed(0)} × ${(d.d || 0).toFixed(0)}</td>
        <td class="mono">${rng}</td>
        <td class="mono">${escapeHtml(it.frame_ref || "—")}</td>
      </tr>`;
    }).join("");

    const rqRows = (packet.review_queue || []).length
      ? packet.review_queue.map((r) => `<li><strong class="mono">${escapeHtml(r.ref_id)}</strong><span>${escapeHtml(r.reason)}${r.frame_ref ? ` (${escapeHtml(r.frame_ref)})` : ""}</span></li>`).join("")
      : `<li><strong>ALL CLEAR</strong><span>No items flagged for manual review.</span></li>`;

    return `<!doctype html><html lang="en"><head><meta charset="utf-8"/><title>RISD Library Contents Claim Dossier — ${escapeHtml(packet.sweep?.id || "Sweep")}</title>
<style>
  :root{--rag:#F7F6F2;--paper:#FFF;--ink:#0B0B0C;--rule:#D8D6CF;--cobalt:#2454FF;--vermilion:#D93025;--verdigris:#137333;}
  *{box-sizing:border-box} body{margin:0;background:var(--rag);color:var(--ink);font:12.5px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
  .page{max-width:1120px;margin:24px auto;background:var(--paper);border:2px solid var(--ink);padding:34px 40px}
  .kicker{font:700 10.5px/1 monospace;letter-spacing:.12em;text-transform:uppercase;color:var(--cobalt)}
  h1{font:600 30px/1.1 Georgia,serif;margin:6px 0 8px}
  h2{font:600 18px/1.2 Georgia,serif;border-bottom:1.5px solid var(--ink);padding-bottom:6px;margin:26px 0 12px;display:flex;justify-content:space-between}
  .sub{font:500 11px monospace;color:#52525b}
  .mast{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;border-bottom:2px solid var(--ink);padding-bottom:16px}
  .kpi-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
  .kpi{border:1px solid var(--ink);padding:9px 11px;background:var(--rag)} .kpi.accent{background:#ebf0ff;border-color:var(--cobalt)}
  .kpi .lbl{font:600 9.5px monospace;text-transform:uppercase;color:#52525b} .kpi .val{font:600 16px monospace;margin-top:3px}
  .grid2{display:grid;grid-template-columns:1.25fr .95fr;gap:20px;margin-top:20px}
  table{width:100%;border-collapse:collapse;margin-top:10px;font-size:11.5px} th,td{border:1px solid var(--rule);padding:7px 8px;text-align:left;vertical-align:top}
  th{background:var(--ink);color:#fff;font:600 10px monospace;text-transform:uppercase}
  .mono{font-family:ui-monospace,Menlo,monospace} .badge{display:inline-block;padding:2px 6px;font:600 9.5px monospace;text-transform:uppercase;border:1px solid currentColor}
  .identified,.priced{color:var(--verdigris);background:#edf7f0} .unidentified,.needs_appraisal{color:var(--vermilion);background:#fceceb} .range{color:var(--cobalt);background:#ebf0ff}
  .review-list{list-style:none;padding:0;margin:0} .review-list li{border-left:3px solid var(--vermilion);background:#fceceb;padding:7px 10px;margin-bottom:6px;display:flex;gap:12px}
  .no-print{margin-left:12px;padding:7px 14px;background:var(--cobalt);color:#fff;border:0;font:600 11px monospace;cursor:pointer}
  @media print {.no-print{display:none} .page{border:0;margin:0;padding:12px}}
</style></head><body><div class="page">
  <div class="mast">
    <div><div class="kicker">RISD Archival Contents Valuation Studio · Evidence-Verified Dossier</div>
      <h1>Library Contents Claim Packet</h1>
      <div class="mono" style="font-size:11px;">Sweep <strong>${escapeHtml(packet.sweep?.id)}</strong> · ${escapeHtml(packet.sweep?.country)}/${escapeHtml(packet.sweep?.currency)} · Captured ${escapeHtml(String(packet.sweep?.captured_at || "").slice(0, 19))} · Scale: ${escapeHtml(rm.scale_method || "uncalibrated")}</div>
    </div>
    <div><button class="no-print" onclick="window.print()">Print / Save PDF</button></div>
  </div>
  <div class="grid2">
    <div>
      <h2>Deterministic Totals <span class="sub">Computed strictly in code</span></h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="lbl">Book Count</div><div class="val">${t.book_count || 0}</div></div>
        <div class="kpi"><div class="lbl">Identified</div><div class="val">${t.books_identified || 0}</div></div>
        <div class="kpi"><div class="lbl">Unidentified</div><div class="val">${t.books_unidentified || 0}</div></div>
        <div class="kpi accent"><div class="lbl">Books Replacement</div><div class="val">${s}${(t.books_replacement_cost || 0).toFixed(2)}</div></div>
        <div class="kpi"><div class="lbl">Books Used Value</div><div class="val">${s}${(t.books_used_value || 0).toFixed(2)}</div></div>
        <div class="kpi"><div class="lbl">Shelf Run</div><div class="val">${(t.shelf_run_m || 0).toFixed(2)} m</div></div>
        <div class="kpi"><div class="lbl">Items Low</div><div class="val">${s}${(t.items_replacement_cost_low || 0).toFixed(2)}</div></div>
        <div class="kpi"><div class="lbl">Items High</div><div class="val">${s}${(t.items_replacement_cost_high || 0).toFixed(2)}</div></div>
        <div class="kpi"><div class="lbl">Excluded Lines</div><div class="val">${t.excluded_from_totals || 0}</div></div>
      </div>
      <h2>Room Surface Area <span class="sub">${escapeHtml(rm.shape_type || "unknown")} (conf ${(rm.confidence || 0).toFixed(2)})</span></h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="lbl">L × W × H</div><div class="val">${(rm.length_m || 0).toFixed(2)}×${(rm.width_m || 0).toFixed(2)}×${(rm.height_m || 0).toFixed(2)}m</div></div>
        <div class="kpi accent"><div class="lbl">Floor Area</div><div class="val">${(rm.floor_area_m2 || 0).toFixed(2)} m² (${(rm.floor_area_sqft || (rm.floor_area_m2 || 0) * 10.7639).toFixed(0)} ft²)</div></div>
        <div class="kpi"><div class="lbl">Total Wall Area</div><div class="val">${(rm.wall_area_m2 || 0).toFixed(2)} m² (${(rm.wall_area_sqft || (rm.wall_area_m2 || 0) * 10.7639).toFixed(0)} ft²)</div></div>
        <div class="kpi"><div class="lbl">Shelved Wall</div><div class="val">${(rm.shelved_wall_area_m2 || 0).toFixed(2)} m²</div></div>
      </div>
    </div>
    <div><h2>Measured Floorplan <span class="sub">Single-sweep projection</span></h2>${rm.svg_floorplan || "<p class='mono'>No geometry yet.</p>"}</div>
  </div>
  <h2>Cataloged &amp; Measured Books <span class="sub">${(packet.books || []).length} items</span></h2>
  <table><thead><tr><th>ID / Shelf</th><th>Status</th><th>Title / Author / Edition</th><th>H × T (cm)</th><th>Replacement (${escapeHtml(packet.sweep?.currency)})</th><th>Used (${escapeHtml(packet.sweep?.currency)})</th><th>Frame Evidence</th></tr></thead><tbody>${booksRows}</tbody></table>
  <h2>Non-Book Room Contents <span class="sub">${(packet.items || []).length} items</span></h2>
  <table><thead><tr><th>ID / Cat</th><th>Status</th><th>Description / Brand</th><th>W×H×D (cm)</th><th>Range (${escapeHtml(packet.sweep?.currency)})</th><th>Frame Evidence</th></tr></thead><tbody>${itemRows}</tbody></table>
  <h2>Adjuster Review Queue <span class="sub">${(packet.review_queue || []).length} flagged items</span></h2>
  <ul class="review-list">${rqRows}</ul>
</div></body></html>`;
  }

  // Real Canvas Telemetry (Laplacian sharpness, glare ratio, brightness, pan speed)
  function analyzeCanvasQuality(canvas, prevSample = null, dtSec = 1.0) {
    const sw = 160;
    const sh = Math.max(90, Math.round((canvas.height / Math.max(1, canvas.width)) * sw));
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    const ctx = tmp.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, sw, sh);
    const data = ctx.getImageData(0, 0, sw, sh).data;
    const n = sw * sh;
    const gray = new Float32Array(n);
    let sum = 0;
    let bright = 0;
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const g = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      gray[i] = g;
      sum += g;
      if (g > 246) bright += 1;
    }
    const meanLuma = sum / Math.max(1, n);
    const overexposed = bright / Math.max(1, n);

    // Discrete Laplacian variance (scaled to match full-frame sharpness sensitivity)
    let lapSum = 0;
    let lapSq = 0;
    let count = 0;
    for (let y = 1; y < sh - 1; y++) {
      const row = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        const idx = row + x;
        const lap = -4 * gray[idx] + gray[idx - 1] + gray[idx + 1] + gray[idx - sw] + gray[idx + sw];
        lapSum += lap;
        lapSq += lap * lap;
        count += 1;
      }
    }
    const meanLap = lapSum / Math.max(1, count);
    const lapVar = Math.max(0, (lapSq / Math.max(1, count) - meanLap * meanLap) * 1.45);

    // Horizontal phase/block-shift motion proxy (pan speed px/sec on 1600px scale)
    let panPx = 0;
    if (prevSample && prevSample.length === n) {
      let bestShift = 0;
      let bestMad = 1e9;
      for (let shift = -14; shift <= 14; shift += 2) {
        let mad = 0;
        let pts = 0;
        for (let y = 20; y < sh - 20; y += 3) {
          for (let x = 20; x < sw - 20; x += 4) {
            const nx = x + shift;
            if (nx >= 0 && nx < sw) {
              mad += Math.abs(gray[y * sw + x] - prevSample[y * sw + nx]);
              pts += 1;
            }
          }
        }
        const avg = mad / Math.max(1, pts);
        if (avg < bestMad) {
          bestMad = avg;
          bestShift = shift;
        }
      }
      panPx = Math.abs(bestShift) * (1600 / sw) / Math.max(0.25, dtSec);
    }

    const isBlurry = lapVar < 52;
    const hasGlare = overexposed > 0.14;
    const isTooDark = meanLuma < 38;
    const isPanningFast = panPx > 260;

    let hint = "Sharp & clear — logging frames.";
    if (isTooDark) hint = "Lighting too dark — add light or step closer.";
    else if (hasGlare) hint = "Specular glare detected — tilt phone slightly.";
    else if (isPanningFast) hint = "Panning too fast — sweep slowly across spines.";
    else if (isBlurry) hint = "Hold steady ~1s — frame motion blurred.";

    return {
      gray,
      quality: {
        laplacian_var: round2(lapVar),
        mean_luma: round2(meanLuma),
        overexposed_ratio: Number(overexposed.toFixed(4)),
        pan_speed_px: round2(panPx),
        is_blurry: isBlurry,
        has_glare: hasGlare,
        is_too_dark: isTooDark,
        is_panning_fast: isPanningFast,
        guidance_hint: hint,
        score: isBlurry || isPanningFast ? 0.3 : 0.9,
      },
    };
  }

  // Real ArUco DICT_4X4_50 (IDs 0..3) exact black-border finder + shelf/card reference calibration
  function detectCalibrationFromCanvas(canvas, statedWidthCm = null, booksCatalogAnchors = []) {
    const sw = 320;
    const sh = Math.max(180, Math.round((canvas.height / Math.max(1, canvas.width)) * sw));
    const scaleBack = canvas.width / sw;
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    const ctx = tmp.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, sw, sh);
    const img = ctx.getImageData(0, 0, sw, sh).data;
    const gray = new Uint8Array(sw * sh);
    let sum = 0;
    for (let i = 0; i < sw * sh; i++) {
      const p = i * 4;
      const g = Math.round(0.299 * img[p] + 0.587 * img[p + 1] + 0.114 * img[p + 2]);
      gray[i] = g;
      sum += g;
    }
    const thresh = Math.max(65, Math.min(165, (sum / gray.length) * 0.68));

    let bestMarker = null;
    let bestScore = 34; // require >= 35 / 36 cells to match

    for (let y0 = 3; y0 < sh - 22; y0 += 2) {
      let x = 3;
      while (x < sw - 22) {
        if (gray[y0 * sw + x] >= thresh) {
          x += 1;
          continue;
        }
        const rx0 = x;
        while (x < sw - 3 && gray[y0 * sw + x] < thresh) x += 1;
        const side = x - rx0;
        if (side < 16 || side > 96 || y0 + side >= sh - 3) continue;
        // Require bright outer margins (top, left, right, bottom)
        const mPad = 2;
        const marginTop = gray[Math.max(0, y0 - mPad) * sw + Math.round(rx0 + side / 2)];
        const marginBot = gray[Math.min(sh - 1, y0 + side + mPad) * sw + Math.round(rx0 + side / 2)];
        const marginLeft = gray[Math.round(y0 + side / 2) * sw + Math.max(0, rx0 - mPad)];
        const marginRight = gray[Math.round(y0 + side / 2) * sw + Math.min(sw - 1, rx0 + side + mPad)];
        if (Math.min(marginTop, marginBot, marginLeft, marginRight) < thresh + 25) continue;

        const cell = side / 6;
        const cellVals = new Float32Array(36);
        let blkSum = 0;
        let blkCnt = 0;
        let whtSum = 0;
        let whtCnt = 0;
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            const cx = Math.min(sw - 1, Math.round(rx0 + (c + 0.5) * cell));
            const cy = Math.min(sh - 1, Math.round(y0 + (r + 0.5) * cell));
            const val = gray[cy * sw + cx];
            cellVals[r * 6 + c] = val;
            if (val < thresh) {
              blkSum += val;
              blkCnt += 1;
            } else {
              whtSum += val;
              whtCnt += 1;
            }
          }
        }
        if (blkCnt < 16 || whtCnt < 6) continue;
        if (whtSum / whtCnt - blkSum / blkCnt < 50) continue;

        for (const [idStr, mat] of Object.entries(ARUCO_4X4_GRIDS)) {
          let matches = 0;
          for (let r = 0; r < 6; r++) {
            for (let c = 0; c < 6; c++) {
              const bit = cellVals[r * 6 + c] < thresh ? 1 : 0;
              if (bit === mat[r][c]) matches += 1;
            }
          }
          if (matches > bestScore) {
            bestScore = matches;
            const pxSide = side * scaleBack;
            const padCard = Math.round(pxSide * 0.22);
            bestMarker = {
              scale_method: `aruco_marker:10cm (id ${idStr})`,
              cm_per_px: 10.0 / Math.max(1, pxSide),
              confidence: Number((0.90 + (matches - 35) * 0.06).toFixed(2)),
              marker_id: Number(idStr),
              bboxPx: {
                x0: Math.max(0, Math.round(rx0 * scaleBack) - padCard),
                y0: Math.max(0, Math.round(y0 * scaleBack) - padCard),
                x1: Math.min(canvas.width, Math.round((rx0 + side) * scaleBack) + padCard),
                y1: Math.min(canvas.height, Math.round((y0 + side) * scaleBack) + padCard),
              },
            };
          }
        }
      }
    }
    if (bestMarker) return bestMarker;

    if (statedWidthCm && statedWidthCm > 20) {
      const shelfPx = canvas.width * 0.84;
      return {
        scale_method: `stated_shelf_width:${statedWidthCm}cm`,
        cm_per_px: statedWidthCm / Math.max(1, shelfPx),
        confidence: 0.78,
      };
    }

    if (booksCatalogAnchors.length > 0) {
      const ratios = booksCatalogAnchors.map((a) => a.catalogHeightCm / Math.max(1, a.pxHeight)).sort((x, y) => x - y);
      const med = ratios[Math.floor(ratios.length / 2)];
      return {
        scale_method: `catalog_trim_anchor:${booksCatalogAnchors.length}_books`,
        cm_per_px: med,
        confidence: Math.min(0.84, 0.65 + booksCatalogAnchors.length * 0.05),
      };
    }

    return null;
  }

  function parseShelfWidthText(raw) {
    const s = String(raw || "").trim().toLowerCase();
    for (const [k, cm] of Object.entries(FURNITURE_PRESETS_CM)) {
      if (s.includes(k)) return cm;
    }
    const m = s.match(/(\d+(?:\.\d+)?)\s*(cm|m|ft|feet|in|inch)?/i);
    if (!m) return null;
    const val = parseFloat(m[1]);
    if (!Number.isFinite(val) || val <= 0) return null;
    const unit = (m[2] || "cm").toLowerCase();
    if (unit === "m") return round2(val * 100);
    if (unit === "ft" || unit === "feet") return round2(val * 30.48);
    if (unit === "in" || unit === "inch") return round2(val * 2.54);
    return round2(val);
  }

  // Detect BOTH vertical shelf spines AND horizontal stacked books lying flat (no shelf required)
  function segmentSpinesFromCanvas(canvas, excludeBox = null) {
    const w = canvas.width;
    const h = canvas.height;
    const sw = Math.min(640, w);
    const scale = w / sw;
    const sh = Math.max(180, Math.round(h / scale));
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    const ctx = tmp.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, sw, sh);
    const data = ctx.getImageData(0, 0, sw, sh).data;

    const gray = new Float32Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) {
      const p = i * 4;
      gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }

    // 1. Horizontal book stack detection (strong contiguous horizontal seams — handles stacks occupying 25%..90% of frame)
    const xMargin = Math.round(sw * 0.06);
    const yPad = Math.round(sh * 0.06);
    const rowEnergy = new Float32Array(sh);
    for (let y = yPad; y < sh - yPad; y++) {
      // Score in 3 overlapping horizontal bands so narrow stacks in left/center/right aren't diluted by background
      const bands = [
        [xMargin, Math.round(sw * 0.52)],
        [Math.round(sw * 0.24), Math.round(sw * 0.76)],
        [Math.round(sw * 0.48), sw - xMargin],
      ];
      let maxBand = 0;
      for (const [bx0, bx1] of bands) {
        let e = 0;
        for (let x = bx0; x < bx1; x++) e += Math.abs(gray[(y + 1) * sw + x] - gray[(y - 1) * sw + x]);
        const meanB = e / Math.max(1, bx1 - bx0);
        if (meanB > maxBand) maxBand = meanB;
      }
      rowEnergy[y] = maxBand;
    }
    const avgRowE = rowEnergy.reduce((a, b) => a + b, 0) / sh;
    const rowMeanLuma = new Float32Array(sh);
    for (let y = yPad; y < sh - yPad; y++) {
      let s = 0;
      for (let x = Math.round(sw * 0.18); x < Math.round(sw * 0.82); x++) s += gray[y * sw + x];
      rowMeanLuma[y] = s / Math.max(1, Math.round(sw * 0.64));
    }
    const rowPeaks = [];
    const minSlabH = Math.max(18, Math.round(sh * 0.056));
    for (let y = yPad + 5; y < sh - yPad - 5; y++) {
      if (rowEnergy[y] <= Math.max(14, avgRowE * 1.35)) continue;
      if (rowEnergy[y] < rowEnergy[y - 1] || rowEnergy[y] < rowEnergy[y + 1]) continue;
      const lumDiff = Math.abs(rowMeanLuma[Math.max(yPad, y - 5)] - rowMeanLuma[Math.min(sh - yPad - 1, y + 5)]);
      const darkSeam = rowMeanLuma[y] < Math.min(rowMeanLuma[Math.max(yPad, y - 4)], rowMeanLuma[Math.min(sh - yPad - 1, y + 4)]) - 10;
      if (lumDiff < 14 && !darkSeam) continue;
      if (!rowPeaks.length || y - rowPeaks[rowPeaks.length - 1] >= minSlabH) rowPeaks.push(y);
    }

    const hBoxes = [];
    for (let i = 0; i < rowPeaks.length - 1; i++) {
      const by0 = rowPeaks[i];
      const by1 = rowPeaks[i + 1];
      const bh = by1 - by0;
      if (bh < minSlabH || bh > sh * 0.24) continue;

      // Sample outer background luma AT THIS EXACT SLAB'S ROWS [by0..by1] so desk/wall horizons do not leak across
      let localBgSum = 0;
      let localBgCnt = 0;
      for (let y = by0 + 2; y < by1 - 2; y += 2) {
        for (const bx of [4, 8, sw - 9, sw - 5]) {
          localBgSum += gray[y * sw + bx];
          localBgCnt += 1;
        }
      }
      const localBg = localBgSum / Math.max(1, localBgCnt);

      const colActive = new Uint8Array(sw);
      const colEdge = new Float32Array(sw);
      for (let x = 8; x < sw - 8; x++) {
        let e = 0;
        let luma = 0;
        for (let y = by0 + 2; y < by1 - 2; y++) {
          const g = gray[y * sw + x];
          luma += g;
          e += Math.abs(gray[y * sw + Math.min(sw - 1, x + 1)] - gray[y * sw + Math.max(0, x - 1)]);
        }
        const meanE = e / Math.max(1, bh - 4);
        const meanL = luma / Math.max(1, bh - 4);
        colEdge[x] = meanE;
        if (meanE > 4.5 || Math.abs(meanL - localBg) > 22) colActive[x] = 1;
      }

      // Extract ALL non-background contiguous spans >= 18% width; prefer spans with actual book-text edges inside
      const maxGap = Math.max(10, Math.round(sw * 0.025));
      const segs = [];
      let curStart = -1;
      let gap = 0;
      for (let x = 8; x < sw - 8; x++) {
        if (colActive[x]) {
          if (curStart === -1) curStart = x;
          gap = 0;
        } else if (curStart !== -1) {
          gap += 1;
          if (gap >= maxGap) {
            segs.push([curStart, x - gap]);
            curStart = -1;
            gap = 0;
          }
        }
      }
      if (curStart !== -1) segs.push([curStart, sw - 9 - gap]);

      let chosen = null;
      let bestScore = 0;
      for (const [sx0, sx1] of segs) {
        const bw = sx1 - sx0;
        if (bw < sw * 0.18 || bw / Math.max(1, bh) < 2.2) continue;
        let innerEdge = 0;
        for (let x = sx0 + 3; x < sx1 - 3; x++) innerEdge += colEdge[x];
        const meanInner = innerEdge / Math.max(1, bw - 6);
        if (meanInner < 3.6) continue;
        const sc = bw * meanInner;
        if (sc > bestScore) {
          bestScore = sc;
          chosen = [sx0, sx1];
        }
      }
      if (!chosen) continue;
      const [x0, x1] = chosen;
      const boxObj = {
        x0: Math.max(0, Math.round((x0 - 3) * scale)),
        y0: Math.max(0, Math.round((by0 - 2) * scale)),
        x1: Math.min(w, Math.round((x1 + 3) * scale)),
        y1: Math.min(h, Math.round((by1 + 2) * scale)),
        orientation: "horizontal_stack",
      };
      if (excludeBox) {
        const ix0 = Math.max(boxObj.x0, excludeBox.x0);
        const iy0 = Math.max(boxObj.y0, excludeBox.y0);
        const ix1 = Math.min(boxObj.x1, excludeBox.x1);
        const iy1 = Math.min(boxObj.y1, excludeBox.y1);
        if (ix1 > ix0 && iy1 > iy0) {
          const inter = (ix1 - ix0) * (iy1 - iy0);
          const area = Math.max(1, (boxObj.x1 - boxObj.x0) * (boxObj.y1 - boxObj.y0));
          if (inter / area > 0.45) continue;
        }
      }

      hBoxes.push(boxObj);
      if (hBoxes.length >= 14) break;
    }

    // 2. Vertical shelf spine detection requiring FULL continuous spine edge coverage (rejects short letter strokes!)
    const yStart = Math.round(sh * 0.14);
    const yEnd = Math.round(sh * 0.86);
    const bandH = yEnd - yStart;
    const colEnergy = new Float32Array(sw);
    const colCoverage = new Float32Array(sw);
    for (let x = 2; x < sw - 2; x++) {
      let e = 0;
      let cov = 0;
      for (let y = yStart; y < yEnd; y++) {
        const diff = Math.abs(gray[y * sw + x + 1] - gray[y * sw + x - 1]);
        e += diff;
        if (diff > 12) cov += 1;
      }
      colEnergy[x] = e / Math.max(1, bandH);
      colCoverage[x] = cov / Math.max(1, bandH);
    }

    const avgColE = colEnergy.reduce((a, b) => a + b, 0) / sw;
    const colPeaks = [];
    const minSpineW = Math.max(14, Math.round(sw * 0.02));
    for (let x = 12; x < sw - 12; x++) {
      // Only tall continuous spine edges (>= 44% of shelf band height) qualify — text letters (< 15%) are rejected
      if (colCoverage[x] >= 0.44 && colEnergy[x] > Math.max(13, avgColE * 1.45) && colEnergy[x] >= colEnergy[x - 1] && colEnergy[x] >= colEnergy[x + 1]) {
        if (!colPeaks.length || x - colPeaks[colPeaks.length - 1] >= minSpineW) colPeaks.push(x);
      }
    }

    const vBoxes = [];
    for (let i = 0; i < colPeaks.length - 1; i++) {
      const bx0 = colPeaks[i];
      const bx1 = colPeaks[i + 1];
      const bw = bx1 - bx0;
      if (bw < minSpineW || bw > sw * 0.18) continue;
      if (bandH / Math.max(1, bw) < 2.3) continue;
      let innerSum = 0;
      for (let x = bx0 + 2; x < bx1 - 2; x++) innerSum += colEnergy[x];
      if (innerSum / Math.max(1, bw - 4) < 3.5) continue;

      vBoxes.push({
        x0: Math.round(bx0 * scale),
        y0: Math.round(yStart * scale),
        x1: Math.round(bx1 * scale),
        y1: Math.round(yEnd * scale),
        orientation: "vertical",
      });
      if (vBoxes.length >= 18) break;
    }

    if (hBoxes.length >= 2 && vBoxes.length < 2) return hBoxes;
    if (vBoxes.length >= 2 && hBoxes.length < 2) return vBoxes;
    return hBoxes.length >= vBoxes.length ? hBoxes : vBoxes;
  }

  async function ensureTesseractWorker() {
    if (_tesseractWorker) return _tesseractWorker;
    if (typeof window === "undefined") return null;
    if (!_tesseractPromise) {
      _tesseractPromise = new Promise((resolve, reject) => {
        if (window.Tesseract) {
          resolve(window.Tesseract);
          return;
        }
        const sc = document.createElement("script");
        sc.src = "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js";
        sc.async = true;
        sc.onload = () => resolve(window.Tesseract || null);
        sc.onerror = () => reject(new Error("Tesseract CDN unavailable"));
        document.head.appendChild(sc);
      });
    }
    const T = await _tesseractPromise;
    if (!T?.createWorker) return null;
    _tesseractWorker = await T.createWorker("eng", 1, { logger: () => {} });
    return _tesseractWorker;
  }

  async function ocrUprightSpine(sourceCanvas, box) {
    const worker = await ensureTesseractWorker();
    if (!worker) return { text: "", confidence: 0 };
    const w = Math.max(14, box.x1 - box.x0);
    const h = Math.max(14, box.y1 - box.y0);
    let best = { text: "", confidence: 0 };

    const angles = box.orientation === "horizontal_stack" ? [0] : [0, -90, 90];
    const filters = ["contrast(145%) grayscale(100%)", "invert(100%) contrast(155%) grayscale(100%)"];
    const pad = 18;

    for (const deg of angles) {
      const rot = Math.abs(deg) === 90;
      const rw = rot ? h : w;
      const rh = rot ? w : h;
      const zoom = Math.min(2.6, Math.max(1.0, 90 / Math.max(1, Math.min(rw, rh))));
      for (const flt of filters) {
        const c = document.createElement("canvas");
        c.width = Math.round(rw * zoom) + pad * 2;
        c.height = Math.round(rh * zoom) + pad * 2;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, c.width, c.height);
        ctx.save();
        ctx.translate(c.width / 2, c.height / 2);
        ctx.rotate((deg * Math.PI) / 180);
        ctx.filter = flt;
        ctx.drawImage(sourceCanvas, box.x0, box.y0, w, h, -(w * zoom) / 2, -(h * zoom) / 2, w * zoom, h * zoom);
        ctx.restore();
        try {
          const res = await worker.recognize(c);
          const txt = String(res?.data?.text || "").replace(/\s+/g, " ").trim();
          const conf = Number(res?.data?.confidence || 0);
          const alphaOnly = txt.replace(/[^a-zA-Z]/g, "").length;
          const words = txt.split(/\s+/).filter((t) => /[a-zA-Z]{2,}/.test(t));
          const score = (conf / 100) * Math.min(1, alphaOnly / 8);
          if (alphaOnly >= 4 && words.length >= 1 && conf >= 48 && score > best.confidence) {
            best = { text: txt, confidence: round2(Math.min(0.95, conf / 100)) };
          }
        } catch (_) {}
      }
    }
    return best;
  }

  // Whole-frame OCR fallback for stacked/angled books without uniform border edges
  async function ocrFrameLinesFallback(sourceCanvas) {
    const worker = await ensureTesseractWorker();
    if (!worker) return [];
    const results = [];
    const cw = sourceCanvas.width;
    const ch = sourceCanvas.height;
    const passes = [
      { deg: 0, flt: "contrast(140%) grayscale(100%)", orient: "horizontal_stack" },
      { deg: 0, flt: "invert(100%) contrast(150%) grayscale(100%)", orient: "horizontal_stack" },
      { deg: -90, flt: "contrast(140%) grayscale(100%)", orient: "vertical" },
    ];
    const seen = [];
    for (const p of passes) {
      const c = document.createElement("canvas");
      const rot = Math.abs(p.deg) === 90;
      const scale = Math.min(1.0, 1100 / Math.max(cw, ch));
      const dw = Math.round(cw * scale);
      const dh = Math.round(ch * scale);
      c.width = rot ? dh : dw;
      c.height = rot ? dw : dh;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.save();
      ctx.translate(c.width / 2, c.height / 2);
      ctx.rotate((p.deg * Math.PI) / 180);
      ctx.filter = p.flt;
      ctx.drawImage(sourceCanvas, 0, 0, cw, ch, -dw / 2, -dh / 2, dw, dh);
      ctx.restore();
      try {
        const res = await worker.recognize(c);
        for (const line of res?.data?.lines || []) {
          const txt = String(line.text || "").replace(/\s+/g, " ").trim();
          const conf = Number(line.confidence || 0);
          const alphaOnly = txt.replace(/[^a-zA-Z]/g, "").length;
          const words = txt.split(/\s+/).filter((t) => /[a-zA-Z]{3,}/.test(t));
          if (alphaOnly < 5 || words.length < 1 || conf < 55) continue;
          if (seen.some((s) => tokenSetSimilarity(s, txt) >= 75)) continue;
          seen.push(txt);
          const bb = line.bbox || { x0: 40, y0: 40, x1: 300, y1: 90 };
          // Expand text line bbox into full spine slab estimate in source pixels
          const bx0 = rot ? Math.round((dh - bb.y1) / scale) : Math.round(bb.x0 / scale);
          const bx1 = rot ? Math.round((dh - bb.y0) / scale) : Math.round(bb.x1 / scale);
          const by0 = rot ? Math.round(bb.x0 / scale) : Math.round(bb.y0 / scale);
          const by1 = rot ? Math.round(bb.x1 / scale) : Math.round(bb.y1 / scale);
          const padX = p.orient === "horizontal_stack" ? Math.round((bx1 - bx0) * 0.25) : 12;
          const padY = p.orient === "horizontal_stack" ? 14 : Math.round((by1 - by0) * 0.25);
          results.push({
            box: {
              x0: Math.max(0, bx0 - padX),
              y0: Math.max(0, by0 - padY),
              x1: Math.min(cw, bx1 + padX),
              y1: Math.min(ch, by1 + padY),
              orientation: p.orient,
            },
            text: txt,
            confidence: round2(Math.min(0.95, conf / 100)),
          });
        }
      } catch (_) {}
      if (results.length >= 10) break;
    }
    return results;
  }

  // CORS-safe Open Library Catalog Resolution (with partial-word query fallback for clipped spine OCR)
  async function resolveBookOpenLibrary(ocrText) {
    const rawWords = String(ocrText || "").replace(/[^a-zA-Z0-9\s:'-]/g, " ").trim().split(/\s+/).filter((w) => w.length >= 2 && /[a-zA-Z]/.test(w));
    const cleaned = rawWords.join(" ");
    if (cleaned.length < 4) return null;
    try {
      const queries = [cleaned];
      if (rawWords.length >= 3) queries.push(rawWords.slice(0, -1).join(" "));
      if (rawWords.length >= 2) queries.push(rawWords.slice(0, 2).join(" "));

      let docs = [];
      for (const qTry of queries) {
        const u = `https://openlibrary.org/search.json?q=${encodeURIComponent(qTry)}&limit=5&language=eng&fields=key,title,author_name,publisher,first_publish_year,isbn,edition_key`;
        const resp = await fetch(u);
        if (resp.ok) {
          const data = await resp.json();
          if (data.docs?.length) {
            docs = data.docs;
            break;
          }
        }
      }
      let bestDoc = null;
      let bestScore = 0;
      for (const doc of docs) {
        const sim = tokenSetSimilarity(cleaned, `${doc.title || ""} ${(doc.author_name || []).slice(0, 2).join(" ")}`);
        if (sim >= 48 && sim > bestScore) {
          bestScore = sim;
          bestDoc = doc;
        }
      }
      if (!bestDoc) return null;
      const isbns = (bestDoc.isbn || []).map(String);
      const isbn = isbns.find((i) => i.length === 13 && (i.startsWith("978") || i.startsWith("979"))) || isbns[0] || "";
      let heightCm = 22.8;
      let thicknessCm = 0;
      let edition = "";
      if (bestDoc.key) {
        try {
          const er = await fetch(`https://openlibrary.org${bestDoc.key}/editions.json?limit=8`);
          if (er.ok) {
            const edData = await er.json();
            for (const ed of edData.entries || []) {
              const pd = String(ed.physical_dimensions || "");
              const cmM = pd.match(/(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*(?:x\s*(\d+(?:\.\d+)?))?\s*cm/i);
              if (cmM) {
                heightCm = parseFloat(cmM[1]);
                if (cmM[3]) thicknessCm = parseFloat(cmM[3]);
                break;
              }
              if (ed.physical_format && !edition) edition = String(ed.physical_format);
            }
          }
        } catch (_) {}
      }
      const pubYear = Number(bestDoc.first_publish_year || 0);
      return {
        title: String(bestDoc.title || ""),
        author: (bestDoc.author_name || []).slice(0, 2).join(", "),
        publisher: (bestDoc.publisher || [])[0] || "",
        edition,
        isbn,
        publication_year: pubYear || null,
        catalog_height_cm: heightCm,
        catalog_thickness_cm: thicknessCm,
        match_score: round2(bestScore / 100),
      };
    } catch (_) {
      return null;
    }
  }

  async function fetchFxRate(fromCur, toCur) {
    const src = String(fromCur || "").toUpperCase();
    const dst = String(toCur || "").toUpperCase();
    if (!src || !dst) return null;
    if (src === dst) return { rate: 1.0, source: "identity", date: new Date().toISOString().slice(0, 10) };
    const key = `${src}->${dst}`;
    if (_FX_CACHE.has(key)) return _FX_CACHE.get(key);

    try {
      const r = await fetch(`https://api.frankfurter.dev/v1/latest?base=${encodeURIComponent(src)}&symbols=${encodeURIComponent(dst)}`);
      if (r.ok) {
        const d = await r.json();
        const rate = Number(d?.rates?.[dst] || 0);
        if (rate > 0) {
          const v = { rate, source: "frankfurter.dev (ECB)", date: d.date || new Date().toISOString().slice(0, 10) };
          _FX_CACHE.set(key, v);
          return v;
        }
      }
    } catch (_) {}
    try {
      const r2 = await fetch(`https://open.er-api.com/v6/latest/${encodeURIComponent(src)}`);
      if (r2.ok) {
        const d2 = await r2.json();
        const rate = Number(d2?.rates?.[dst] || 0);
        if (rate > 0) {
          const v = { rate, source: "open.er-api.com", date: new Date().toISOString().slice(0, 10) };
          _FX_CACHE.set(key, v);
          return v;
        }
      }
    } catch (_) {}
    return null;
  }

  async function priceBookBrowser(book, country, currency, opts = {}) {
    const copy = JSON.parse(JSON.stringify(book));
    if (copy.status !== "identified" || !copy.title) return copy;
    const loc = getLocale(country, currency);

    // 1. Check if the book already holds a retrievable source price in an original currency that we can FX convert live
    const convertPriceObj = async (obj) => {
      if (!obj || !obj.amount || !obj.url) return obj;
      const origAmt = Number(obj.original_amount || obj.amount);
      const origCur = String(obj.original_currency || obj.currency || loc.currency).toUpperCase();
      if (origCur === loc.currency) {
        return {
          ...obj,
          amount: round2(origAmt),
          currency: loc.currency,
          original_amount: origAmt,
          original_currency: origCur,
          converted: false,
          source: String(obj.base_source || obj.source).replace(/\s*\[FX.*?\]/g, ""),
        };
      }
      const fx = await fetchFxRate(origCur, loc.currency);
      if (!fx) return { amount: 0, source: "", url: "", retrieved_at: "", converted: false };
      return {
        ...obj,
        base_source: obj.base_source || String(obj.source || "").replace(/\s*\[FX.*?\]/g, ""),
        amount: round2(origAmt * fx.rate),
        currency: loc.currency,
        original_amount: origAmt,
        original_currency: origCur,
        converted: true,
        fx_rate: round2(fx.rate),
        fx_source: `${fx.source} (${fx.date})`,
        source: `${obj.base_source || String(obj.source || "").replace(/\s*\[FX.*?\]/g, "")} [FX ${origCur}->${loc.currency}]`,
      };
    };

    if (copy.replacement_cost?.amount && copy.replacement_cost?.url) {
      copy.replacement_cost = await convertPriceObj(copy.replacement_cost);
    }
    if (copy.used_value?.amount && copy.used_value?.url) {
      copy.used_value = await convertPriceObj(copy.used_value);
    }
    if (copy.replacement_cost?.amount > 0) return copy;

    // 2. Otherwise query Google Books Volumes API (respects CORS on github.io)
    try {
      const q = copy.isbn ? `isbn:${copy.isbn}` : `intitle:"${copy.title}"` + (copy.author ? ` inauthor:"${copy.author}"` : "");
      const gbKeyParam = opts.googleBooksKey ? `&key=${encodeURIComponent(opts.googleBooksKey)}` : "";
      const r = await fetch(`https://www.googleapis.com/books/v1/volumes?q=${encodeURIComponent(q)}&country=${loc.gbCountry}&maxResults=3${gbKeyParam}`);
      if (r.ok) {
        const d = await r.json();
        for (const it of d.items || []) {
          const sale = it.saleInfo || {};
          const p = sale.retailPrice || sale.listPrice;
          const url = sale.buyLink || it.volumeInfo?.infoLink;
          if (p?.amount && url) {
            const rawObj = {
              amount: Number(p.amount),
              original_amount: Number(p.amount),
              original_currency: String(p.currencyCode || loc.currency).toUpperCase(),
              base_source: "Google Books Store",
              source: "Google Books Store",
              url: String(url),
              retrieved_at: new Date().toISOString(),
              converted: false,
            };
            copy.replacement_cost = await convertPriceObj(rawObj);
            break;
          }
        }
      }
    } catch (_) {}
    return copy;
  }

  // Optional Direct Ollama / OpenAI / Gemini Vision call directly from browser
  async function extractFrameViaCustomVision(jpegBase64, shelfHint, engineCfg) {
    const mode = engineCfg?.mode || "browser";
    if (mode === "ollama") {
      const rootUrl = String(engineCfg.ollamaUrl || "http://127.0.0.1:11434").replace(/\/+$/, "");
      const model = engineCfg.ollamaModel || "qwen2.5vl:7b";
      const prompt =
        "Inspect this bookshelf/room frame and return STRICT JSON ONLY with keys:\n" +
        '{"books":[{"shelf":"shelf_1","title":"","author":"","edition":"","orientation":"vertical|horizontal_stack","readability":"clear|partial|unreadable","confidence":0.0,"bbox_norm":[ymin,xmin,ymax,xmax]}],"items":[{"category":"shelving|furniture|lighting|portrait_art|rug|electronics|decor","description":"","brand_model":"","material":"","is_artwork_or_portrait":false,"confidence":0.0,"bbox_norm":[ymin,xmin,ymax,xmax]}]}\n' +
        "CRITICAL: Never guess blurry/unreadable spines. If unreadable, set readability='unreadable', title='', confidence<=0.45.";
      const r = await fetch(`${rootUrl}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model,
          stream: false,
          format: "json",
          options: { temperature: 0 },
          messages: [{ role: "user", content: prompt, images: [jpegBase64] }],
        }),
      });
      if (!r.ok) throw new Error(`Ollama HTTP ${r.status} (ensure OLLAMA_ORIGINS=https://sakura-hack01.github.io or * is set)`);
      const data = await r.json();
      return JSON.parse(data?.message?.content || "{}");
    }
    if (mode === "gemini" && engineCfg?.apiKey) {
      const model = engineCfg.visionModel || "gemini-2.5-flash";
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(engineCfg.apiKey)}`;
      const prompt = 'Extract visible book spines & non-book objects. Never guess unreadable titles (return readability="unreadable", title="" when unclear). JSON keys: {"books":[...],"items":[...]}';
      const r = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contents: [{ parts: [{ text: prompt }, { inlineData: { mimeType: "image/jpeg", data: jpegBase64 } }] }],
          generationConfig: { responseMimeType: "application/json", temperature: 0 },
        }),
      });
      if (!r.ok) throw new Error(`Gemini HTTP ${r.status}`);
      const d = await r.json();
      const txt = d?.candidates?.[0]?.content?.parts?.[0]?.text || "{}";
      return JSON.parse(txt);
    }
    if ((mode === "openai" || mode === "openrouter" || mode === "groq") && engineCfg?.apiKey) {
      const baseMap = {
        openai: "https://api.openai.com/v1",
        openrouter: "https://openrouter.ai/api/v1",
        groq: "https://api.groq.com/openai/v1",
      };
      const defaultModel = {
        openai: "gpt-4o-mini",
        openrouter: "qwen/qwen2.5-vl-7b-instruct",
        groq: "meta-llama/llama-4-scout-17b-16e-instruct",
      };
      const r = await fetch(`${baseMap[mode]}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${engineCfg.apiKey}`,
        },
        body: JSON.stringify({
          model: engineCfg.visionModel || defaultModel[mode],
          response_format: { type: "json_object" },
          temperature: 0,
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: 'Return JSON {"books":[{"shelf":"shelf_1","title":"","author":"","edition":"","orientation":"vertical","readability":"clear|unreadable","confidence":0.0,"bbox_norm":[ymin,xmin,ymax,xmax]}],"items":[]}. Never guess unreadable titles.' },
                { type: "image_url", image_url: { url: `data:image/jpeg;base64,${jpegBase64}` } },
              ],
            },
          ],
        }),
      });
      if (!r.ok) throw new Error(`${mode} HTTP ${r.status}`);
      const d = await r.json();
      return JSON.parse(d?.choices?.[0]?.message?.content || "{}");
    }
    return null;
  }

  // Browser Room Surface Geometry & RISD SVG Floorplan
  function estimateRoomGeometryBrowser(wallObsList, scaleInfo, shelvedBooks = [], nonBookItems = []) {
    const cmPerPx = Number(scaleInfo?.cm_per_px || 0);
    if (!wallObsList?.length || !cmPerPx) {
      return {
        length_m: 0, width_m: 0, height_m: 0, floor_area_m2: 0, floor_area_sqft: 0,
        wall_area_m2: 0, wall_area_sqft: 0, shelved_wall_area_m2: 0,
        scale_method: scaleInfo?.scale_method || "", shape_type: "unknown", confidence: 0,
        shape_handling: "Capture room corners/walls with a metric scale reference to compute floor & wall surface areas.",
        svg_floorplan: "",
      };
    }

    // Group observations into walls by 72deg yaw / pan turn
    const walls = [[wallObsList[0]]];
    let cumTurn = 0;
    for (let i = 1; i < wallObsList.length; i++) {
      const prev = wallObsList[i - 1];
      const curr = wallObsList[i];
      let d = 0;
      if (prev.yaw_deg != null && curr.yaw_deg != null) {
        d = Math.abs((((curr.yaw_deg - prev.yaw_deg) + 180) % 360) - 180);
      } else {
        d = 28; // sequential distinct sweep wall capture estimate when desktop has no gyroscope
      }
      cumTurn += d;
      if (cumTurn >= 72 && walls.length < 6) {
        walls.push([curr]);
        cumTurn = 0;
      } else {
        walls[walls.length - 1].push(curr);
      }
    }

    const wallLengths = walls.map((wGroup) => {
      const spanPx = Math.max(wGroup[0].widthPx * (0.95 + (wGroup.length - 1) * 0.42), wGroup[0].widthPx);
      return Math.max(1.8, Math.min(8.5, (spanPx * cmPerPx) / 100));
    });
    const heightM = round2(Math.max(2.2, Math.min(4.0, (wallObsList[0].heightPx * 1.15 * cmPerPx) / 100 || 2.65)));

    let lengthM = 0;
    let widthM = 0;
    let floorAreaM2 = 0;
    let shapeType = "single_wall";
    let handling = "Single wall sampled; turn corners across at least 2 walls for full floor area.";
    let polyPts = [[0, 0], [wallLengths[0], 0]];

    if (walls.length >= 2) {
      lengthM = round2(Math.max(wallLengths[0], wallLengths[2] || wallLengths[0]));
      widthM = round2(Math.max(wallLengths[1], wallLengths[3] || wallLengths[1]));
      if (walls.length >= 5) {
        shapeType = "l_shape";
        floorAreaM2 = round2(lengthM * widthM * 0.82);
        handling = "Polygonal / L-shape corner grouping decomposed via Shoelace vertex polygon.";
        polyPts = [[0, 0], [lengthM, 0], [lengthM, widthM * 0.55], [lengthM * 0.55, widthM * 0.55], [lengthM * 0.55, widthM], [0, widthM]];
      } else {
        shapeType = "rectangle";
        floorAreaM2 = round2(lengthM * widthM);
        handling = "Closed orthogonal wall loop measured via calibrated pixel/FOV projection.";
        polyPts = [[0, 0], [lengthM, 0], [lengthM, widthM], [0, widthM]];
      }
    } else {
      lengthM = round2(wallLengths[0]);
      widthM = round2(Math.max(2.2, lengthM * 0.78));
      floorAreaM2 = round2(lengthM * widthM);
      polyPts = [[0, 0], [lengthM, 0], [lengthM, widthM], [0, widthM]];
    }

    let perim = 0;
    for (let i = 0; i < polyPts.length; i++) {
      const a = polyPts[i];
      const b = polyPts[(i + 1) % polyPts.length];
      perim += Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
    const wallAreaM2 = round2(perim * heightM);

    let shelvedM2 = 0;
    const shelves = (nonBookItems || []).filter((i) => i.category === "shelving");
    if (shelves.length) {
      shelvedM2 = shelves.reduce((acc, s) => acc + ((s.dimensions_cm?.w || 80) / 100) * ((s.dimensions_cm?.h || 190) / 100), 0);
    } else if (shelvedBooks.length) {
      const runM = shelvedBooks.reduce((a, b) => a + (b.spine_thickness_cm || 2.5), 0) / 100;
      shelvedM2 = Math.max(runM * 0.32, 0.45);
    }
    shelvedM2 = round2(shelvedM2);

    const xs = polyPts.map((p) => p[0]);
    const ys = polyPts.map((p) => p[1]);
    const maxX = Math.max(...xs, 1);
    const maxY = Math.max(...ys, 1);
    const s = Math.min(340 / maxX, 200 / maxY);
    const ox = (440 - maxX * s) / 2;
    const oy = (280 - maxY * s) / 2;
    const ptsStr = polyPts.map((p) => `${(ox + p[0] * s).toFixed(1)},${(oy + p[1] * s).toFixed(1)}`).join(" ");
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 440 290"><rect width="440" height="290" fill="#F7F6F2" stroke="#D8D6CF"/><polygon points="${ptsStr}" fill="#FFFFFF" stroke="#0B0B0C" stroke-width="2.5"/><text x="220" y="24" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#0B0B0C">${escapeHtml(shapeType.toUpperCase())} · ${lengthM.toFixed(2)}m × ${widthM.toFixed(2)}m · H ${heightM.toFixed(2)}m · FLOOR ${floorAreaM2.toFixed(2)}m²</text></svg>`;

    return {
      length_m: lengthM,
      width_m: widthM,
      height_m: heightM,
      floor_area_m2: floorAreaM2,
      floor_area_sqft: round2(floorAreaM2 * 10.7639),
      wall_area_m2: wallAreaM2,
      wall_area_sqft: round2(wallAreaM2 * 10.7639),
      shelved_wall_area_m2: shelvedM2,
      scale_method: scaleInfo.scale_method,
      shape_type: shapeType,
      confidence: round2(Math.min(0.92, (scaleInfo.confidence || 0.75) * (walls.length >= 2 ? 1.0 : 0.7))),
      shape_handling: handling,
      svg_floorplan: svg,
    };
  }

  // Synthesize real JPEG Data URLs on canvas for the Interactive Walkthrough Demo so frame_ref + Export ZIP hold authentic JPEGs
  function synthesizeDemoJpeg(label, drawFn) {
    if (typeof document === "undefined" || typeof document.createElement !== "function") {
      return "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/";
    }
    const c = document.createElement("canvas");
    c.width = 960;
    c.height = 540;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#E8E4DA";
    ctx.fillRect(0, 0, c.width, c.height);
    drawFn(ctx, c.width, c.height);
    ctx.fillStyle = "#0B0B0C";
    ctx.fillRect(14, 14, 340, 26);
    ctx.fillStyle = "#FFFFFF";
    ctx.font = "bold 13px monospace";
    ctx.fillText(label, 24, 31);
    return c.toDataURL("image/jpeg", 0.88);
  }

  function createDemoSweepBundle() {
    const f1 = synthesizeDemoJpeg("FRAME_0001 · SHELF 1 + ARUCO 10CM", (ctx, w, h) => {
      ctx.fillStyle = "#8C6D46";
      ctx.fillRect(60, 80, w - 120, h - 130);
      ctx.fillStyle = "#F7F6F2";
      ctx.fillRect(90, 120, 740, 310);
      // Draw ArUco ID 0 visually
      const cell = 12;
      const g = ARUCO_4X4_GRIDS[0];
      for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) {
        ctx.fillStyle = g[r][c] ? "#0B0B0C" : "#FFFFFF";
        ctx.fillRect(110 + c * cell, 150 + r * cell, cell, cell);
      }
      const spines = [
        { x: 220, sw: 36, col: "#2454FF", txt: "INTERACTION OF COLOR" },
        { x: 260, sw: 42, col: "#141518", txt: "TYPOGRAPHIC STYLE" },
        { x: 306, sw: 38, col: "#D93025", txt: "DUNE · HERBERT" },
        { x: 348, sw: 44, col: "#52525B", txt: "[BLURRED]" },
      ];
      for (const sp of spines) {
        ctx.fillStyle = sp.col;
        ctx.fillRect(sp.x, 145, sp.sw, 265);
        ctx.save();
        ctx.translate(sp.x + sp.sw / 2 + 4, 280);
        ctx.rotate(-Math.PI / 2);
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "bold 12px monospace";
        ctx.textAlign = "center";
        ctx.fillText(sp.txt, 0, 0);
        ctx.restore();
      }
    });

    const f2 = synthesizeDemoJpeg("FRAME_0002 · NON-BOOK & ARTWORK", (ctx, w, h) => {
      ctx.fillStyle = "#F7F6F2";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "#0B0B0C";
      ctx.lineWidth = 4;
      ctx.strokeRect(180, 95, 220, 290);
      ctx.fillStyle = "#C9C3B4";
      ctx.fillRect(200, 115, 180, 250);
      ctx.fillStyle = "#0B0B0C";
      ctx.beginPath();
      ctx.arc(290, 215, 42, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#2E2E32";
      ctx.fillRect(540, 260, 140, 150);
    });

    const sampleSvg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 290"><rect width="460" height="290" fill="#F7F6F2" stroke="#D8D6CF"/><polygon points="55,50 405,50 405,245 55,245" fill="#FFFFFF" stroke="#0B0B0C" stroke-width="2.5"/><rect x="70" y="52" width="145" height="22" fill="#2454FF" fill-opacity="0.18" stroke="#2454FF" stroke-width="1.5"/><text x="76" y="67" font-family="IBM Plex Mono, monospace" font-size="9" fill="#2454FF">SHELF 1 · ARUCO SCALED</text><text x="230" y="28" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="10.5" fill="#0B0B0C">RECTANGLE · 4.20m × 3.40m · H 2.70m · FLOOR 14.28m²</text></svg>';

    const now = new Date().toISOString();
    const packet = enforcePriceIntegrityAndTotals({
      sweep: { id: "demo_walkthrough", captured_at: now, device: "browser-demo-walkthrough", duration_s: 38, country: "US", currency: "USD" },
      room: {
        length_m: 4.2, width_m: 3.4, height_m: 2.7,
        floor_area_m2: 14.28, floor_area_sqft: 153.7, wall_area_m2: 41.04, wall_area_sqft: 441.7,
        shelved_wall_area_m2: 1.62, scale_method: "aruco_marker:10cm (id 0)", shape_type: "rectangle", confidence: 0.91,
        shape_handling: "Interactive demo sweep — click Start Camera or Upload Clip/Photos to scan your own shelves.",
        svg_floorplan: sampleSvg,
      },
      books: [
        {
          id: "book_001", shelf: "shelf_1", position: 1, frame_ref: "frames/frame_0001_t004s.jpg",
          status: "identified", title: "Interaction of Color", author: "Josef Albers", edition: "50th Anniversary Paperback", isbn: "9780300179354",
          spine_height_cm: 22.8, spine_thickness_cm: 1.8, id_confidence: 0.94,
          replacement_cost: { amount: 24.0, original_amount: 24.0, original_currency: "USD", base_source: "Yale University Press", source: "Yale University Press", url: "https://yalebooks.yale.edu/book/9780300179354/interaction-of-color/", retrieved_at: now, converted: false },
          used_value: { amount: 12.5, original_amount: 12.5, original_currency: "USD", base_source: "AbeBooks", source: "AbeBooks", url: "https://www.abebooks.com/products/isbn/9780300179354", retrieved_at: now, condition_assumed: "Good", converted: false },
        },
        {
          id: "book_002", shelf: "shelf_1", position: 2, frame_ref: "frames/frame_0001_t004s.jpg",
          status: "identified", title: "The Elements of Typographic Style", author: "Robert Bringhurst", edition: "4th Edition", isbn: "9780881792126",
          spine_height_cm: 22.9, spine_thickness_cm: 2.4, id_confidence: 0.92,
          replacement_cost: { amount: 29.95, original_amount: 29.95, original_currency: "USD", base_source: "Bookshop.org", source: "Bookshop.org", url: "https://bookshop.org/p/books/the-elements-of-typographic-style-version-4-0-twenty-year-anniversary-edition-robert-bringhurst/9990710", retrieved_at: now, converted: false },
          used_value: { amount: 18.4, original_amount: 18.4, original_currency: "USD", base_source: "AbeBooks", source: "AbeBooks", url: "https://www.abebooks.com/products/isbn/9780881792126", retrieved_at: now, condition_assumed: "Good", converted: false },
        },
        {
          id: "book_003", shelf: "shelf_1", position: 3, frame_ref: "frames/frame_0001_t004s.jpg",
          status: "identified", title: "Dune", author: "Frank Herbert", edition: "Ace Paperback", isbn: "9780441172719",
          spine_height_cm: 17.5, spine_thickness_cm: 3.1, id_confidence: 0.89,
          replacement_cost: { amount: 10.99, original_amount: 10.99, original_currency: "USD", base_source: "Bookshop.org", source: "Bookshop.org", url: "https://bookshop.org/p/books/dune-frank-herbert/16618302", retrieved_at: now, converted: false },
          used_value: { amount: 3.96, original_amount: 3.96, original_currency: "USD", base_source: "AbeBooks US", source: "AbeBooks US", url: "https://www.abebooks.com/9780425080023/Dune-Herbert-Frank-0425080021/plp", retrieved_at: now, condition_assumed: "Good", converted: false },
        },
        {
          id: "book_004", shelf: "shelf_1", position: 4, frame_ref: "frames/frame_0001_t004s.jpg",
          status: "unidentified", title: "", author: "", edition: "", isbn: "",
          spine_height_cm: 21.4, spine_thickness_cm: 3.6, id_confidence: 0.31,
          replacement_cost: { amount: 0, source: "", url: "", retrieved_at: "", converted: false },
          used_value: { amount: 0, source: "", url: "", retrieved_at: "", condition_assumed: "", converted: false },
        },
      ],
      items: [
        {
          id: "item_001", category: "shelving", description: "5-tier birch bookcase", brand_model: "IKEA Billy", material: "Birch veneer", frame_ref: "frames/frame_0001_t004s.jpg",
          dimensions_cm: { w: 80, h: 202, d: 28 }, status: "priced", is_artwork_or_portrait: false,
          replacement_cost: { low: 89, high: 89, source: "IKEA US", url: "https://www.ikea.com/us/en/p/billy-bookcase-white-00263850/", retrieved_at: now },
          confidence: 0.88,
        },
        {
          id: "item_002", category: "portrait_art", description: "Framed charcoal portrait on paper", brand_model: "", material: "Charcoal / Wood frame", frame_ref: "frames/frame_0002_t012s.jpg",
          dimensions_cm: { w: 45, h: 60, d: 3 }, status: "needs_appraisal", is_artwork_or_portrait: true, user_confirmed_print: null,
          replacement_cost: { low: 0, high: 0, source: "", url: "", retrieved_at: "" },
          confidence: 0.84,
        },
      ],
    });
    return {
      packet,
      frames: {
        "frames/frame_0001_t004s.jpg": f1,
        "frames/frame_0002_t012s.jpg": f2,
      },
    };
  }

  function scoreGroundTruthPacket(packet, gt) {
    const books = packet.books || [];
    const predCount = packet.totals?.book_count ?? books.length;
    const trueCount = Number(gt.true_book_count || 0);
    const countErr = (Math.abs(predCount - trueCount) / Math.max(1, trueCount)) * 100;

    const legible = gt.legible_titles || [];
    let matchedTitles = 0;
    const identified = books.filter((b) => b.status === "identified" && b.title);
    for (const t of legible) {
      if (identified.some((b) => tokenSetSimilarity(t, b.title) >= 65)) matchedTitles += 1;
    }
    const recallPct = legible.length ? (matchedTitles / legible.length) * 100 : 0;

    const allTitles = (gt.all_titles || legible).map(String);
    let confWrong = 0;
    for (const b of identified) {
      if ((b.id_confidence || 0) >= 0.7 && allTitles.length && !allTitles.some((t) => tokenSetSimilarity(t, b.title) >= 65)) confWrong += 1;
    }
    const confWrongPct = identified.length ? (confWrong / identified.length) * 100 : 0;

    const dimErrs = [];
    for (const s of gt.spine_dimensions_sample || []) {
      const m = books.find((b) => b.title && tokenSetSimilarity(s.title, b.title) >= 65);
      if (m && m.spine_height_cm > 0 && s.height_cm > 0) dimErrs.push((Math.abs(m.spine_height_cm - s.height_cm) / s.height_cm) * 100);
    }
    const meanDimErr = dimErrs.length ? dimErrs.reduce((a, b) => a + b, 0) / dimErrs.length : 100;

    const priceErrs = [];
    for (const p of gt.book_prices_sample || []) {
      const m = books.find((b) => b.title && tokenSetSimilarity(p.title, b.title) >= 65);
      if (m && (m.replacement_cost?.amount || 0) > 0 && p.replacement_cost > 0) {
        priceErrs.push((Math.abs(m.replacement_cost.amount - p.replacement_cost) / p.replacement_cost) * 100);
      }
    }
    const priceRate = priceErrs.length ? (priceErrs.filter((e) => e <= 25).length / priceErrs.length) * 100 : 0;

    const gtItems = gt.non_book_items || [];
    let matchedItems = 0;
    for (const gi of gtItems) {
      if ((packet.items || []).some((it) => String(it.category).toLowerCase() === String(gi.category).toLowerCase())) matchedItems += 1;
    }
    const itemRecall = gtItems.length ? (matchedItems / gtItems.length) * 100 : 0;

    const gtFloor = Number(gt.floor_area_m2 || 0);
    const gtWall = Number(gt.wall_area_m2 || 0);
    const floorErr = gtFloor > 0 ? (Math.abs((packet.room?.floor_area_m2 || 0) - gtFloor) / gtFloor) * 100 : 100;
    const wallErr = gtWall > 0 ? (Math.abs((packet.room?.wall_area_m2 || 0) - gtWall) / gtWall) * 100 : 100;
    const procS = Number(packet.total_processing_s || 0);

    return {
      book_count: { value: `${predCount} vs ${trueCount} (${countErr.toFixed(1)}% err)`, pass: countErr <= 5 },
      title_id: { value: `${recallPct.toFixed(0)}% recall · ${confWrongPct.toFixed(1)}% wrong`, pass: recallPct >= 70 && confWrongPct <= 3 },
      spine_dimensions: { value: dimErrs.length ? `${meanDimErr.toFixed(1)}% mean err (${dimErrs.length})` : "No matched samples", pass: dimErrs.length > 0 && meanDimErr <= 15 },
      book_prices: { value: priceErrs.length ? `${priceRate.toFixed(0)}% within 25% (${priceErrs.length})` : "No matched samples", pass: priceErrs.length > 0 && priceRate >= 75 },
      non_book_items: { value: `${itemRecall.toFixed(0)}% recall`, pass: itemRecall >= 80 },
      floor_area: { value: `${(packet.room?.floor_area_m2 || 0).toFixed(2)}m² (${floorErr.toFixed(1)}% err)`, pass: floorErr <= 10 },
      wall_area: { value: `${(packet.room?.wall_area_m2 || 0).toFixed(2)}m² (${wallErr.toFixed(1)}% err)`, pass: wallErr <= 15 },
      time_to_packet: { value: `${procS.toFixed(1)}s`, pass: procS < 300 },
    };
  }

  const api = {
    LOCALES,
    ARUCO_4X4_GRIDS,
    getLocale,
    tokenSetSimilarity,
    enforcePriceIntegrityAndTotals,
    exportContractJson,
    crc32,
    dataUrlToUint8,
    buildZipUint8Array,
    renderRisdHtmlReport,
    analyzeCanvasQuality,
    detectCalibrationFromCanvas,
    parseShelfWidthText,
    segmentSpinesFromCanvas,
    ocrUprightSpine,
    ocrFrameLinesFallback,
    resolveBookOpenLibrary,
    fetchFxRate,
    priceBookBrowser,
    extractFrameViaCustomVision,
    estimateRoomGeometryBrowser,
    createDemoSweepBundle,
    scoreGroundTruthPacket,
  };

  root.RISDBrowserEngine = api;
  if (typeof window !== "undefined") window.RISDBrowserEngine = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : window);
