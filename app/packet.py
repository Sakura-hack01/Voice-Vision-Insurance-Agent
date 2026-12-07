"""Deterministic claim packet builder, totals calculator, audit checker, and RISD HTML/PDF exporter."""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
from typing import Any

from jinja2 import Template
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import get_locale
from app.schemas import ClaimPacket, PacketTotals, ReviewQueueItem


def enforce_price_integrity_and_compute_totals(packet: ClaimPacket) -> ClaimPacket:
    """Deterministically enforce anti-hallucination guards, compute totals from lines, and populate review_queue.

    Totals are NEVER authored by a language model.
    """
    active_books = [b for b in packet.books if not b.excluded_by_user]
    active_items = [it for it in packet.items if not it.excluded_by_user]
    review: list[ReviewQueueItem] = []

    books_identified = 0
    books_unidentified = 0
    books_appraisal = 0
    books_repl_total = 0.0
    books_used_total = 0.0
    shelf_run_cm = 0.0
    excluded_count = 0

    for bk in active_books:
        # Anti-hallucination guard: zero out any price lacking a verifiable URL
        if (bk.replacement_cost.amount or 0) > 0 and not bk.replacement_cost.url.strip():
            bk.replacement_cost.amount = 0.0
            bk.replacement_cost.source = ""
            review.append(
                ReviewQueueItem(
                    ref_id=bk.id,
                    reason="Replacement price stripped: missing retrievable source URL.",
                    category="pricing_integrity",
                    frame_ref=bk.frame_ref,
                )
            )
        if (bk.used_value.amount or 0) > 0 and not bk.used_value.url.strip():
            bk.used_value.amount = 0.0
            bk.used_value.source = ""
            review.append(
                ReviewQueueItem(
                    ref_id=bk.id,
                    reason="Used market price stripped: missing retrievable source URL.",
                    category="pricing_integrity",
                    frame_ref=bk.frame_ref,
                )
            )

        if bk.spine_thickness_cm > 0:
            shelf_run_cm += bk.spine_thickness_cm
        else:
            review.append(
                ReviewQueueItem(
                    ref_id=bk.id,
                    reason="Missing calibrated spine thickness measurement.",
                    category="measurement",
                    frame_ref=bk.frame_ref,
                )
            )

        if bk.status == "unidentified":
            books_unidentified += 1
            excluded_count += 1
            review.append(
                ReviewQueueItem(
                    ref_id=bk.id,
                    reason=f"Unreadable spine on {bk.shelf or 'shelf'} (confidence {bk.id_confidence:.2f}); manual title check needed.",
                    category="unidentified_book",
                    frame_ref=bk.frame_ref,
                )
            )
        elif bk.status == "needs_appraisal":
            books_appraisal += 1
            excluded_count += 1
            review.append(
                ReviewQueueItem(
                    ref_id=bk.id,
                    reason=bk.appraisal_reason or "Rare, signed, antiquarian, or high-value book requires human appraisal.",
                    category="appraisal",
                    frame_ref=bk.frame_ref,
                )
            )
        else:
            books_identified += 1
            repl_amt = float(bk.replacement_cost.amount or 0.0)
            used_amt = float(bk.used_value.amount or 0.0)
            if repl_amt > 0:
                books_repl_total += repl_amt
            if used_amt > 0:
                books_used_total += used_amt
            if repl_amt <= 0 and used_amt <= 0:
                excluded_count += 1
                review.append(
                    ReviewQueueItem(
                        ref_id=bk.id,
                        reason=f"No verifiable price source found for '{bk.title}'; excluded from monetary totals.",
                        category="no_price",
                        frame_ref=bk.frame_ref,
                    )
                )
            elif repl_amt <= 0 or used_amt <= 0:
                missing_kind = "replacement cost" if repl_amt <= 0 else "used market value"
                review.append(
                    ReviewQueueItem(
                        ref_id=bk.id,
                        reason=f"Missing {missing_kind} source for '{bk.title}'.",
                        category="partial_price",
                        frame_ref=bk.frame_ref,
                    )
                )
            if bk.replacement_cost.converted or bk.used_value.converted:
                review.append(
                    ReviewQueueItem(
                        ref_id=bk.id,
                        reason=f"Price converted from foreign market for '{bk.title}'; verify local retail availability.",
                        category="fx_converted",
                        frame_ref=bk.frame_ref,
                    )
                )
            if bk.id_confidence < 0.72:
                review.append(
                    ReviewQueueItem(
                        ref_id=bk.id,
                        reason=f"Low identification confidence ({bk.id_confidence:.2f}) for '{bk.title}'; confirm spine text in frame.",
                        category="low_confidence",
                        frame_ref=bk.frame_ref,
                    )
                )

    items_low_total = 0.0
    items_high_total = 0.0
    items_appraisal = 0

    for it in active_items:
        if (it.replacement_cost.low or 0) > 0 and not it.replacement_cost.url.strip():
            it.replacement_cost.low = 0.0
            it.replacement_cost.high = 0.0
            it.replacement_cost.source = ""
            review.append(
                ReviewQueueItem(
                    ref_id=it.id,
                    reason=f"Item '{it.description}' price stripped: missing retrievable source URL.",
                    category="pricing_integrity",
                    frame_ref=it.frame_ref,
                )
            )

        if it.is_artwork_or_portrait and it.user_confirmed_print is not True:
            it.status = "needs_appraisal"
            it.replacement_cost.low = 0.0
            it.replacement_cost.high = 0.0

        if it.status == "needs_appraisal":
            items_appraisal += 1
            excluded_count += 1
            review.append(
                ReviewQueueItem(
                    ref_id=it.id,
                    reason=f"Artwork/portrait '{it.description}' defaults to specialist appraisal (not confirmed as a print).",
                    category="appraisal",
                    frame_ref=it.frame_ref,
                )
            )
        else:
            low_v = float(it.replacement_cost.low or 0.0)
            high_v = float(it.replacement_cost.high or low_v)
            if low_v > 0:
                items_low_total += low_v
                items_high_total += high_v
            else:
                excluded_count += 1
                review.append(
                    ReviewQueueItem(
                        ref_id=it.id,
                        reason=f"No verifiable replacement price found for {it.category} '{it.description}'.",
                        category="no_price",
                        frame_ref=it.frame_ref,
                    )
                )

    # Room confidence / scale warnings
    if packet.room.confidence < 0.55 or not packet.room.scale_method or packet.room.scale_method == "uncalibrated":
        review.append(
            ReviewQueueItem(
                ref_id="room",
                reason=f"Room measurement confidence is low ({packet.room.confidence:.2f}, scale='{packet.room.scale_method}'); verify wall/floor dimensions.",
                category="room_geometry",
                frame_ref="",
            )
        )

    packet.books = active_books
    packet.items = active_items
    packet.totals = PacketTotals(
        book_count=len(active_books),
        books_identified=books_identified,
        books_unidentified=books_unidentified,
        shelf_run_m=round(shelf_run_cm / 100.0, 3),
        books_replacement_cost=round(books_repl_total, 2),
        books_used_value=round(books_used_total, 2),
        items_replacement_cost_low=round(items_low_total, 2),
        items_replacement_cost_high=round(items_high_total, 2),
        excluded_from_totals=excluded_count,
        books_needs_appraisal=books_appraisal,
        items_count=len(active_items),
        items_needs_appraisal=items_appraisal,
        currency=packet.sweep.currency,
    )
    packet.review_queue = review
    return packet


def run_independent_auditor(packet: ClaimPacket) -> list[str]:
    """Independent deterministic checker pass (Stretch Goal) auditing packet consistency and outliers."""
    findings: list[str] = []
    for bk in packet.books:
        if bk.spine_height_cm > 45.0 or (0 < bk.spine_height_cm < 10.0):
            findings.append(f"{bk.id}: Unusual spine height {bk.spine_height_cm} cm — verify scale calibration.")
        if bk.spine_thickness_cm > 12.0 or (0 < bk.spine_thickness_cm < 0.3):
            findings.append(f"{bk.id}: Unusual spine thickness {bk.spine_thickness_cm} cm — check adjacent spine split.")
        if (bk.used_value.amount or 0) > (bk.replacement_cost.amount or 0) > 0 and bk.status == "identified":
            findings.append(f"{bk.id}: Used market value exceeds new replacement cost — candidate collectible/out-of-print edition.")
        if not bk.frame_ref:
            findings.append(f"{bk.id}: Missing frame_ref evidence link.")
    if packet.room.floor_area_m2 > 0 and packet.room.shelved_wall_area_m2 > packet.room.wall_area_m2 > 0:
        findings.append("Room audit: shelved_wall_area_m2 exceeds total wall_area_m2 — check shelving bounding boxes.")
    packet.audit_findings = findings
    return findings


def export_contract_json(packet: ClaimPacket) -> dict[str, Any]:
    """Return the clean JSON dictionary strictly honoring every required field of the Output Contract."""
    return packet.model_dump()


_RISD_HTML_TEMPLATE = Template("""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Library Contents Claim Packet — {{ packet.sweep.id }}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet" />
  <style>
    :root {
      --rag: #F7F6F2;
      --paper: #FFFFFF;
      --ink: #0B0B0C;
      --muted: #52525B;
      --rule: #D8D6CF;
      --cobalt: #2454FF;
      --cobalt-wash: #EBF0FF;
      --vermilion: #D93025;
      --verdigris: #137333;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--rag);
      color: var(--ink);
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    .page {
      max-width: 1120px;
      margin: 28px auto;
      background: var(--paper);
      border: 1.5px solid var(--ink);
      padding: 40px 44px;
    }
    .masthead {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 24px;
      align-items: end;
      border-bottom: 2px solid var(--ink);
      padding-bottom: 20px;
      margin-bottom: 28px;
    }
    .kicker {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--cobalt);
      margin-bottom: 8px;
    }
    h1 {
      font-family: 'Newsreader', Georgia, serif;
      font-weight: 600;
      font-size: 36px;
      line-height: 1.08;
      letter-spacing: -0.02em;
      margin: 0;
    }
    .seal {
      width: 68px;
      height: 68px;
      border: 1.5px solid var(--ink);
      border-radius: 50%;
      display: grid;
      place-items: center;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 9px;
      text-align: center;
      line-height: 1.2;
      font-weight: 600;
      letter-spacing: 0.06em;
    }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      border: 1px solid var(--ink);
      margin-bottom: 28px;
    }
    .meta-cell {
      padding: 10px 12px;
      border-right: 1px solid var(--rule);
    }
    .meta-cell:last-child { border-right: 0; }
    .meta-label {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
    }
    .meta-val {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 14px;
      font-weight: 600;
      margin-top: 3px;
    }
    .summary-grid {
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 24px;
      margin-bottom: 32px;
    }
    .panel {
      border: 1px solid var(--ink);
      padding: 18px 20px;
      background: var(--rag);
    }
    h2 {
      font-family: 'Newsreader', Georgia, serif;
      font-size: 22px;
      font-weight: 600;
      margin: 0 0 12px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--ink);
      display: flex;
      justify-content: space-between;
      align-items: baseline;
    }
    h2 span.sub {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      font-weight: 500;
      color: var(--muted);
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
    }
    .kpi {
      background: var(--paper);
      border: 1px solid var(--rule);
      padding: 10px 12px;
    }
    .kpi .val {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 18px;
      font-weight: 600;
      color: var(--ink);
    }
    .kpi.accent .val { color: var(--cobalt); }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 28px;
      font-size: 12px;
    }
    th {
      text-align: left;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      padding: 9px 8px;
      border-top: 1.5px solid var(--ink);
      border-bottom: 1.5px solid var(--ink);
      background: var(--rag);
    }
    td {
      padding: 8px;
      border-bottom: 1px solid var(--rule);
      vertical-align: top;
    }
    .mono { font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }
    .badge {
      display: inline-block;
      padding: 2px 6px;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      border: 1px solid currentColor;
    }
    .badge.identified, .badge.priced { color: var(--verdigris); background: #EDF7F0; }
    .badge.range { color: var(--cobalt); background: var(--cobalt-wash); }
    .badge.unidentified, .badge.needs_appraisal { color: var(--vermilion); background: #FCECEB; }
    a { color: var(--cobalt); text-decoration: none; border-bottom: 1px solid rgba(36,84,255,0.35); }
    a:hover { border-bottom-color: var(--cobalt); }
    .floorplan-wrap svg { width: 100%; height: auto; display: block; }
    .review-list { list-style: none; padding: 0; margin: 0 0 28px; }
    .review-list li {
      padding: 8px 12px;
      border-left: 3px solid var(--vermilion);
      background: #FFFDFB;
      border-bottom: 1px solid var(--rule);
      display: flex;
      gap: 12px;
    }
    .foot {
      border-top: 1.5px solid var(--ink);
      padding-top: 14px;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
    }
    @media print {
      body { background: #fff; }
      .page { margin: 0; border: 0; padding: 16px; }
    }
  </style>
</head>
<body>
  <div class="page">
    <header class="masthead">
      <div>
        <div class="kicker">RISD Archival Contents Valuation Studio · Evidence-Verified Adjuster Packet</div>
        <h1>Library Contents Claim Dossier</h1>
      </div>
      <div class="seal">ARCHIVE<br/>VERIFIED<br/>{{ packet.sweep.country }}·{{ packet.sweep.currency }}</div>
    </header>

    <section class="meta-grid">
      <div class="meta-cell"><div class="meta-label">Sweep ID</div><div class="meta-val">{{ packet.sweep.id }}</div></div>
      <div class="meta-cell"><div class="meta-label">Captured</div><div class="meta-val">{{ packet.sweep.captured_at[:19] }}</div></div>
      <div class="meta-cell"><div class="meta-label">Duration</div><div class="meta-val">{{ "%.1f"|format(packet.sweep.duration_s) }} s</div></div>
      <div class="meta-cell"><div class="meta-label">Locale</div><div class="meta-val">{{ packet.sweep.country }} / {{ packet.sweep.currency }}</div></div>
      <div class="meta-cell"><div class="meta-label">Scale Method</div><div class="meta-val">{{ packet.room.scale_method or 'uncalibrated' }}</div></div>
      <div class="meta-cell"><div class="meta-label">Processing Cost</div><div class="meta-val">${{ "%.4f"|format(packet.total_estimated_cost_usd) }}</div></div>
    </section>

    <section class="summary-grid">
      <div class="panel">
        <h2>Deterministic Totals <span class="sub">Computed strictly in code</span></h2>
        <div class="kpi-grid">
          <div class="kpi"><div class="meta-label">Total Books</div><div class="val">{{ packet.totals.book_count }}</div></div>
          <div class="kpi"><div class="meta-label">Identified</div><div class="val">{{ packet.totals.books_identified }}</div></div>
          <div class="kpi"><div class="meta-label">Unidentified</div><div class="val">{{ packet.totals.books_unidentified }}</div></div>
          <div class="kpi accent"><div class="meta-label">Books Replacement</div><div class="val">{{ sym }}{{ "%.2f"|format(packet.totals.books_replacement_cost) }}</div></div>
          <div class="kpi"><div class="meta-label">Books Used Value</div><div class="val">{{ sym }}{{ "%.2f"|format(packet.totals.books_used_value) }}</div></div>
          <div class="kpi"><div class="meta-label">Shelf Run</div><div class="val">{{ "%.2f"|format(packet.totals.shelf_run_m) }} m</div></div>
          <div class="kpi"><div class="meta-label">Items Range Low</div><div class="val">{{ sym }}{{ "%.2f"|format(packet.totals.items_replacement_cost_low) }}</div></div>
          <div class="kpi"><div class="meta-label">Items Range High</div><div class="val">{{ sym }}{{ "%.2f"|format(packet.totals.items_replacement_cost_high) }}</div></div>
          <div class="kpi"><div class="meta-label">Excluded Lines</div><div class="val">{{ packet.totals.excluded_from_totals }}</div></div>
        </div>
        <h2 style="margin-top:18px;">Room Surface Area <span class="sub">Shape: {{ packet.room.shape_type }} (conf {{ "%.2f"|format(packet.room.confidence) }})</span></h2>
        <div class="kpi-grid">
          <div class="kpi"><div class="meta-label">Dimensions</div><div class="val">{{ "%.2f"|format(packet.room.length_m) }}×{{ "%.2f"|format(packet.room.width_m) }}×{{ "%.2f"|format(packet.room.height_m) }}m</div></div>
          <div class="kpi accent"><div class="meta-label">Floor Area</div><div class="val">{{ "%.2f"|format(packet.room.floor_area_m2) }} m² <small>({{ "%.0f"|format(packet.room.floor_area_sqft) }} ft²)</small></div></div>
          <div class="kpi"><div class="meta-label">Total Wall Area</div><div class="val">{{ "%.2f"|format(packet.room.wall_area_m2) }} m² <small>({{ "%.0f"|format(packet.room.wall_area_sqft) }} ft²)</small></div></div>
          <div class="kpi"><div class="meta-label">Shelved Wall Area</div><div class="val">{{ "%.2f"|format(packet.room.shelved_wall_area_m2) }} m²</div></div>
          <div class="kpi" style="grid-column: span 2;"><div class="meta-label">Geometry Note</div><div style="font-size:11px;margin-top:4px;">{{ packet.room.shape_handling }}</div></div>
        </div>
      </div>
      <div class="panel floorplan-wrap">
        <h2>Measured Plan <span class="sub">Single-sweep projection</span></h2>
        {{ packet.room.svg_floorplan | safe }}
      </div>
    </section>

    <h2>Cataloged &amp; Measured Books <span class="sub">{{ packet.books|length }} items</span></h2>
    <table>
      <thead>
        <tr>
          <th>ID / Shelf</th><th>Status</th><th>Title / Author / Edition</th><th>Dimensions (cm)</th>
          <th>Replacement ({{ packet.sweep.currency }})</th><th>Used ({{ packet.sweep.currency }})</th><th>Evidence Frame</th>
        </tr>
      </thead>
      <tbody>
        {% for b in packet.books %}
        <tr>
          <td class="mono"><strong>{{ b.id }}</strong><br/>{{ b.shelf }} #{{ b.position }}</td>
          <td><span class="badge {{ b.status }}">{{ b.status }}</span><br/><span class="mono" style="font-size:10px;">conf {{ "%.2f"|format(b.id_confidence) }}</span></td>
          <td>
            <strong>{{ b.title or '— Unidentified Spine —' }}</strong><br/>
            <span>{{ b.author }}{% if b.edition %} · {{ b.edition }}{% endif %}{% if b.isbn %} · ISBN {{ b.isbn }}{% endif %}</span>
            {% if b.raw_spine_text %}<br/><span class="mono" style="font-size:10px;color:#52525B;">OCR: "{{ b.raw_spine_text[:55] }}"</span>{% endif %}
          </td>
          <td class="mono">{{ "%.1f"|format(b.spine_height_cm) }} × {{ "%.2f"|format(b.spine_thickness_cm) }}<br/><span style="font-size:10px;color:#52525B;">{{ b.condition_grade }}</span></td>
          <td class="mono">
            {% if b.replacement_cost.amount %}
              <strong>{{ sym }}{{ "%.2f"|format(b.replacement_cost.amount) }}</strong>{% if b.replacement_cost.converted %} (FX){% endif %}<br/>
              <a href="{{ b.replacement_cost.url }}" target="_blank">{{ b.replacement_cost.source }}</a><br/>
              <span style="font-size:10px;color:#52525B;">{{ b.replacement_cost.retrieved_at[:10] }}</span>
            {% else %}—{% endif %}
          </td>
          <td class="mono">
            {% if b.used_value.amount %}
              <strong>{{ sym }}{{ "%.2f"|format(b.used_value.amount) }}</strong>{% if b.used_value.converted %} (FX){% endif %}<br/>
              <a href="{{ b.used_value.url }}" target="_blank">{{ b.used_value.source }}</a> ({{ b.used_value.condition_assumed }})<br/>
              <span style="font-size:10px;color:#52525B;">{{ b.used_value.retrieved_at[:10] }}</span>
            {% else %}—{% endif %}
          </td>
          <td class="mono"><a href="{{ b.frame_ref }}">{{ b.frame_ref }}</a></td>
        </tr>
        {% endfor %}
      </tbody>
    </table>

    <h2>Non-Book Room Contents <span class="sub">{{ packet.items|length }} items</span></h2>
    <table>
      <thead>
        <tr>
          <th>ID / Cat</th><th>Status</th><th>Description / Brand / Material</th><th>Dims W×H×D (cm)</th>
          <th>Replacement Range ({{ packet.sweep.currency }})</th><th>Evidence Frame</th>
        </tr>
      </thead>
      <tbody>
        {% for it in packet.items %}
        <tr>
          <td class="mono"><strong>{{ it.id }}</strong><br/>{{ it.category }}</td>
          <td><span class="badge {{ it.status }}">{{ it.status }}</span></td>
          <td><strong>{{ it.description }}</strong>{% if it.brand_model %}<br/>Model: {{ it.brand_model }}{% endif %}{% if it.material %}<br/>Material: {{ it.material }}{% endif %}</td>
          <td class="mono">{{ "%.0f"|format(it.dimensions_cm.w) }} × {{ "%.0f"|format(it.dimensions_cm.h) }} × {{ "%.0f"|format(it.dimensions_cm.d) }}</td>
          <td class="mono">
            {% if it.replacement_cost.low %}
              <strong>{{ sym }}{{ "%.2f"|format(it.replacement_cost.low) }} – {{ sym }}{{ "%.2f"|format(it.replacement_cost.high) }}</strong><br/>
              <a href="{{ it.replacement_cost.url }}" target="_blank">{{ it.replacement_cost.source }}</a>
            {% else %}—{% endif %}
          </td>
          <td class="mono"><a href="{{ it.frame_ref }}">{{ it.frame_ref }}</a></td>
        </tr>
        {% endfor %}
      </tbody>
    </table>

    <h2>Adjuster Review Queue <span class="sub">{{ packet.review_queue|length }} flagged items</span></h2>
    <ul class="review-list">
      {% for rq in packet.review_queue %}
      <li><strong class="mono">{{ rq.ref_id }}</strong><span>{{ rq.reason }}{% if rq.frame_ref %} (<a href="{{ rq.frame_ref }}">{{ rq.frame_ref }}</a>){% endif %}</span></li>
      {% else %}
      <li><strong>ALL CLEAR</strong><span>No items flagged for manual review.</span></li>
      {% endfor %}
    </ul>

    {% if packet.stage_metrics %}
    <h2>Stage Latency &amp; Cost Audit <span class="sub">Total {{ "%.2f"|format(packet.total_processing_s) }}s</span></h2>
    <table>
      <thead><tr><th>Pipeline Stage</th><th>Latency (ms)</th><th>Est. Cost (USD)</th><th>Notes</th></tr></thead>
      <tbody>
        {% for st in packet.stage_metrics %}
        <tr><td class="mono">{{ st.stage }}</td><td class="mono">{{ "%.0f"|format(st.latency_ms) }}</td><td class="mono">${{ "%.5f"|format(st.estimated_cost_usd) }}</td><td>{{ st.details }}</td></tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}

    <footer class="foot">
      <span>Generated deterministically from claim_packet.json · No LLM-authored totals or unverified prices</span>
      <span>RISD Editorial Swiss Template</span>
    </footer>
  </div>
</body>
</html>
""")


def render_risd_html_report(packet: ClaimPacket) -> str:
    """Render the human-readable RISD Swiss-grid HTML claim report directly from ClaimPacket."""
    locale = get_locale(packet.sweep.country, packet.sweep.currency)
    return _RISD_HTML_TEMPLATE.render(packet=packet, sym=locale.currency_symbol)


def render_risd_pdf_report(packet: ClaimPacket) -> bytes:
    """Render a crisp RISD-themed PDF report from ClaimPacket using ReportLab."""
    locale = get_locale(packet.sweep.country, packet.sweep.currency)
    sym = locale.currency_symbol
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=LETTER,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"Library Contents Claim Packet {packet.sweep.id}",
    )

    ink = colors.HexColor("#0B0B0C")
    rag = colors.HexColor("#F7F6F2")
    cobalt = colors.HexColor("#2454FF")
    rule = colors.HexColor("#D8D6CF")
    vermilion = colors.HexColor("#D93025")

    styles = getSampleStyleSheet()
    kicker_style = ParagraphStyle("Kicker", parent=styles["Normal"], fontName="Courier-Bold", fontSize=8, textColor=cobalt, spaceAfter=4)
    title_style = ParagraphStyle("TitleRisd", parent=styles["Title"], fontName="Times-Bold", fontSize=22, textColor=ink, alignment=0, spaceAfter=8)
    h2_style = ParagraphStyle("H2Risd", parent=styles["Heading2"], fontName="Times-Bold", fontSize=14, textColor=ink, spaceBefore=12, spaceAfter=6)
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontName="Helvetica", fontSize=8, leading=10, textColor=ink)

    story: list[Any] = [
        Paragraph("RISD ARCHIVAL CONTENTS VALUATION STUDIO · EVIDENCE-VERIFIED DOSSIER", kicker_style),
        Paragraph("Library Contents Claim Packet", title_style),
        Paragraph(
            f"Sweep <b>{html.escape(packet.sweep.id)}</b> · Locale <b>{packet.sweep.country}/{packet.sweep.currency}</b> · "
            f"Captured <b>{html.escape(packet.sweep.captured_at[:19])}</b> · Scale <b>{html.escape(packet.room.scale_method or 'uncalibrated')}</b>",
            cell_style,
        ),
        Spacer(1, 10),
    ]

    summary_rows = [
        ["Books Count", str(packet.totals.book_count), "Identified", str(packet.totals.books_identified), "Unidentified", str(packet.totals.books_unidentified)],
        ["Books Replacement", f"{sym}{packet.totals.books_replacement_cost:,.2f}", "Books Used", f"{sym}{packet.totals.books_used_value:,.2f}", "Shelf Run", f"{packet.totals.shelf_run_m:.2f} m"],
        ["Items Range", f"{sym}{packet.totals.items_replacement_cost_low:,.2f} - {sym}{packet.totals.items_replacement_cost_high:,.2f}", "Excluded Lines", str(packet.totals.excluded_from_totals), "Floor / Wall Area", f"{packet.room.floor_area_m2:.1f} / {packet.room.wall_area_m2:.1f} m2"],
        ["Room Dims (LxWxH)", f"{packet.room.length_m:.2f}x{packet.room.width_m:.2f}x{packet.room.height_m:.2f} m", "Shelved Wall", f"{packet.room.shelved_wall_area_m2:.2f} m2", "Shape", packet.room.shape_type],
    ]
    t_sum = Table(summary_rows, colWidths=[1.1 * inch, 1.3 * inch, 1.0 * inch, 1.1 * inch, 1.1 * inch, 1.5 * inch])
    t_sum.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), rag),
                ("GRID", (0, 0), (-1, -1), 0.6, ink),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (1, 0), (1, -1), "Courier-Bold"),
                ("FONTNAME", (3, 0), (3, -1), "Courier-Bold"),
                ("FONTNAME", (5, 0), (5, -1), "Courier-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([t_sum, Spacer(1, 10), Paragraph("Cataloged & Measured Books", h2_style)])

    book_rows = [["ID", "Status", "Title / Author", "H×T (cm)", "Repl.", "Used", "Frame"]]
    for b in packet.books:
        repl_s = f"{sym}{b.replacement_cost.amount:.2f}" if b.replacement_cost.amount else "-"
        used_s = f"{sym}{b.used_value.amount:.2f}" if b.used_value.amount else "-"
        book_rows.append(
            [
                b.id,
                b.status,
                Paragraph(html.escape((b.title or "[Unidentified Spine]") + (f" — {b.author}" if b.author else "")), cell_style),
                f"{b.spine_height_cm:.1f}×{b.spine_thickness_cm:.1f}",
                repl_s,
                used_s,
                Paragraph(html.escape(b.frame_ref), cell_style),
            ]
        )
    t_books = Table(book_rows, colWidths=[0.7 * inch, 0.9 * inch, 2.3 * inch, 0.75 * inch, 0.75 * inch, 0.75 * inch, 1.0 * inch], repeatRows=1)
    t_books.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ink),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Courier-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, rule),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([t_books, Spacer(1, 10), Paragraph("Non-Book Contents", h2_style)])

    item_rows = [["ID", "Category", "Status", "Description", "W×H×D (cm)", "Range", "Frame"]]
    for it in packet.items:
        rng = f"{sym}{it.replacement_cost.low:.0f}-{sym}{it.replacement_cost.high:.0f}" if it.replacement_cost.low else "-"
        item_rows.append(
            [
                it.id,
                it.category,
                it.status,
                Paragraph(html.escape(it.description + (f" ({it.brand_model})" if it.brand_model else "")), cell_style),
                f"{it.dimensions_cm.w:.0f}×{it.dimensions_cm.h:.0f}×{it.dimensions_cm.d:.0f}",
                rng,
                Paragraph(html.escape(it.frame_ref), cell_style),
            ]
        )
    t_items = Table(item_rows, colWidths=[0.7 * inch, 0.85 * inch, 0.9 * inch, 2.0 * inch, 0.9 * inch, 0.85 * inch, 0.95 * inch], repeatRows=1)
    t_items.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ink),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Courier-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, rule),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([t_items, Spacer(1, 10), Paragraph("Adjuster Review Queue", h2_style)])

    rq_rows = [["Ref", "Reason"]] + [[rq.ref_id, Paragraph(html.escape(rq.reason), cell_style)] for rq in packet.review_queue]
    if len(rq_rows) == 1:
        rq_rows.append(["ALL CLEAR", "No flagged lines."])
    t_rq = Table(rq_rows, colWidths=[1.0 * inch, 6.15 * inch], repeatRows=1)
    t_rq.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), vermilion),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Courier-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, rule),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_rq)
    doc.build(story)
    return buf.getvalue()


def save_packet_bundle(packet: ClaimPacket, output_dir: Path) -> dict[str, Path]:
    """Write claim_packet.json, claim_report.html, and claim_report.pdf into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "claim_packet.json"
    html_path = output_dir / "claim_report.html"
    pdf_path = output_dir / "claim_report.pdf"

    json_path.write_text(json.dumps(export_contract_json(packet), indent=2), encoding="utf-8")
    html_path.write_text(render_risd_html_report(packet), encoding="utf-8")
    pdf_path.write_bytes(render_risd_pdf_report(packet))
    return {"json": json_path, "html": html_path, "pdf": pdf_path}
