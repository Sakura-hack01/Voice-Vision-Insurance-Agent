"""Background multi-stage orchestrator for live sweep extraction, pricing, geometry, and packet export."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from rapidfuzz import fuzz

from app.books import deduplicate_books, extract_spines_from_frame
from app.calibration import MetricCalibration, calibrate_from_stated_shelf
from app.config import KNOWN_BOOKCASES_CM, SESSIONS_DIR, get_locale, get_model_settings
from app.frame_quality import FrameTrackerState, analyze_frame_quality, decode_jpeg_bytes, should_persist_keyframe
from app.items import deduplicate_items, extract_items_from_frame
from app.llm_provider import detect_provider_status, has_any_vision_or_live_client
from app.packet import (
    enforce_price_integrity_and_compute_totals,
    run_independent_auditor,
    save_packet_bundle,
)
from app.pricing import price_inventory_batch
from app.room_geometry import SweepWallObservation, compute_room_geometry, detect_ceiling_floor_lines_cv
from app.schemas import (
    BookRecord,
    ClaimPacket,
    FrameQualityReport,
    NonBookItem,
    RoomGeometry,
    StageMetrics,
    SweepMetadata,
)


@dataclass
class KeyframeTaskRecord:
    frame_ref: str
    abs_path: Path
    timestamp_s: float
    zone_label: str = "auto"
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    pan_dx_px: float = 0.0
    is_wall_overview: bool = False
    processed: bool = False


@dataclass
class SweepSession:
    session_id: str
    owner: str
    country: str = "US"
    currency: str = "USD"
    device: str = "browser-camera"
    captured_at: str = field(default_factory=lambda: datetime.now(timezone.utc).replace(microsecond=0).isoformat())
    started_monotonic: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    tool_activity: list[dict[str, Any]] = field(default_factory=list)
    quality_history: list[dict[str, Any]] = field(default_factory=list)
    last_quality: Optional[FrameQualityReport] = None
    tracker: FrameTrackerState = field(default_factory=FrameTrackerState)

    # Latest incoming frame (768px preview or up to 1920px high-res burst)
    latest_frame_bytes: Optional[bytes] = None
    latest_frame_at: float = 0.0
    latest_yaw_deg: Optional[float] = None
    latest_pitch_deg: Optional[float] = None
    frame_counter: int = 0

    # Calibration & incremental extraction state
    keyframes: list[KeyframeTaskRecord] = field(default_factory=list)
    calibration: Optional[MetricCalibration] = None
    stated_shelf_widths_cm: dict[str, float] = field(default_factory=dict)
    excluded_shelves: set[str] = field(default_factory=set)
    excluded_terms: set[str] = field(default_factory=set)
    book_overrides: list[dict[str, str]] = field(default_factory=list)
    print_confirmations: dict[str, bool] = field(default_factory=dict)

    raw_books: list[BookRecord] = field(default_factory=list)
    raw_items: list[NonBookItem] = field(default_factory=list)
    wall_observations: list[SweepWallObservation] = field(default_factory=list)
    deduped_books: list[BookRecord] = field(default_factory=list)
    deduped_items: list[NonBookItem] = field(default_factory=list)
    room: RoomGeometry = field(default_factory=RoomGeometry)
    final_packet: Optional[ClaimPacket] = None
    stage_timings: dict[str, list[float]] = field(default_factory=dict)
    stage_costs_usd: dict[str, float] = field(default_factory=dict)

    live_model: str = ""
    live_socket: Any = None
    deleted: bool = False
    process_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)

    @property
    def session_dir(self) -> Path:
        d = SESSIONS_DIR / self.session_id
        (d / "frames").mkdir(parents=True, exist_ok=True)
        (d / "crops").mkdir(parents=True, exist_ok=True)
        return d


def _record_stage_metric(session: SweepSession, stage: str, elapsed_ms: float, est_cost_usd: float = 0.0) -> None:
    session.stage_timings.setdefault(stage, []).append(elapsed_ms)
    session.stage_costs_usd[stage] = session.stage_costs_usd.get(stage, 0.0) + est_cost_usd


def apply_overrides_to_inventory(session: SweepSession) -> None:
    """Apply live voice overrides (exclusions, first editions, print confirmations) deterministically."""
    for bk in session.raw_books:
        if bk.shelf.lower() in session.excluded_shelves:
            bk.excluded_by_user = True
        for term in session.excluded_terms:
            if term and (term in bk.title.lower() or term in bk.shelf.lower() or term in bk.raw_spine_text.lower()):
                bk.excluded_by_user = True
        for ov in session.book_overrides:
            tgt = ov["target"].lower()
            if tgt in bk.title.lower() or tgt in bk.shelf.lower() or tgt in bk.id.lower() or tgt in bk.raw_spine_text.lower():
                if ov["action"] == "mark_first_edition":
                    bk.edition = ov.get("value") or "First Edition (policyholder stated)"
                    bk.status = "needs_appraisal"
                    bk.appraisal_reason = "Policyholder identified as First Edition — specialist appraisal required"
                elif ov["action"] == "mark_signed":
                    bk.edition = (bk.edition + " · Signed").strip(" ·")
                    bk.status = "needs_appraisal"
                    bk.appraisal_reason = "Policyholder identified as Signed/Inscribed copy — specialist appraisal required"

    for it in session.raw_items:
        for term in session.excluded_terms:
            if term and (term in it.description.lower() or term in it.category.lower() or term in it.wall_id.lower()):
                it.excluded_by_user = True
        if it.is_artwork_or_portrait:
            for tgt, is_print in session.print_confirmations.items():
                if not tgt or tgt in it.description.lower() or tgt in it.category.lower() or tgt == "all" or "portrait" in tgt or "art" in tgt:
                    it.user_confirmed_print = is_print
                    if is_print:
                        it.status = "priced" if it.brand_model else "range"
                    else:
                        it.status = "needs_appraisal"


def refresh_live_inventory(session: SweepSession) -> None:
    """Recompute deduplicated books, items, and live room preview without running external pricing."""
    apply_overrides_to_inventory(session)
    session.deduped_books = deduplicate_books(session.raw_books)
    session.deduped_items = deduplicate_items(session.raw_items)
    session.room = compute_room_geometry(
        session.wall_observations,
        session.deduped_items,
        fallback_calibration=session.calibration,
    )


async def ingest_incoming_frame(
    session: SweepSession,
    jpeg_bytes: bytes,
    *,
    yaw_deg: Optional[float] = None,
    pitch_deg: Optional[float] = None,
    high_res: bool = False,
    zone_label: str = "auto",
    force_save: bool = False,
) -> tuple[Optional[FrameQualityReport], Optional[KeyframeTaskRecord]]:
    """Analyze frame quality synchronously and persist high-res keyframes when sharp/novel."""
    img = decode_jpeg_bytes(jpeg_bytes)
    if img is None:
        return None, None

    ts_s = max(0.0, time.monotonic() - session.started_monotonic)
    session.latest_frame_bytes = jpeg_bytes
    session.latest_frame_at = time.monotonic()
    if yaw_deg is not None:
        session.latest_yaw_deg = yaw_deg
    if pitch_deg is not None:
        session.latest_pitch_deg = pitch_deg

    frame_id = f"f_{len(session.quality_history) + 1:04d}"
    report, novelty = analyze_frame_quality(img, frame_id, ts_s, session.tracker)
    session.last_quality = report
    session.quality_history.append(report.model_dump())
    session.quality_history = session.quality_history[-120:]

    saved_kf: Optional[KeyframeTaskRecord] = None
    if high_res or force_save or should_persist_keyframe(report, novelty, session.tracker):
        session.frame_counter += 1
        fname = f"frame_{session.frame_counter:04d}_t{int(round(ts_s)):03d}s.jpg"
        abs_path = session.session_dir / "frames" / fname
        abs_path.write_bytes(jpeg_bytes)
        rel_ref = f"frames/{fname}"
        report.saved_path = rel_ref
        # Update last-saved thumbnail in tracker
        small_gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        session.tracker.last_saved_small_gray = small_gray
        session.tracker.last_saved_timestamp_s = ts_s

        saved_kf = KeyframeTaskRecord(
            frame_ref=rel_ref,
            abs_path=abs_path,
            timestamp_s=ts_s,
            zone_label=zone_label,
            yaw_deg=yaw_deg if yaw_deg is not None else session.latest_yaw_deg,
            pitch_deg=pitch_deg if pitch_deg is not None else session.latest_pitch_deg,
            pan_dx_px=report.pan_speed_px * 1.0,
        )
        session.keyframes.append(saved_kf)

    return report, saved_kf


async def process_keyframe_incremental(
    session: SweepSession,
    kf: KeyframeTaskRecord,
    genai_client: Any = None,
) -> dict[str, Any]:
    """Process one saved keyframe through calibration, spine extraction, item extraction, and wall observation."""
    async with session.process_lock:
        if session.deleted or kf.processed:
            return {"processed": False}
        img = cv2.imread(str(kf.abs_path))
        if img is None:
            kf.processed = True
            return {"processed": False}

        h, w = img.shape[:2]
        t0 = time.monotonic()

        # Check if user stated a shelf width before calibration
        if session.calibration is None and session.stated_shelf_widths_cm:
            first_w = next(iter(session.stated_shelf_widths_cm.values()))
            cal_stated = calibrate_from_stated_shelf(img, first_w, frame_ref=kf.frame_ref)
            if cal_stated is not None:
                session.calibration = cal_stated

        # Run spine + item extraction concurrently
        crop_dir = str(session.session_dir / "crops")
        (books, frame_cal), items = await asyncio.gather(
            extract_spines_from_frame(
                img,
                kf.frame_ref,
                genai_client=genai_client,
                calibration=session.calibration,
                country=session.country,
                crop_dir=crop_dir,
            ),
            extract_items_from_frame(
                img,
                kf.frame_ref,
                genai_client=genai_client,
                calibration=session.calibration,
                wall_id_hint=kf.zone_label if "wall" in kf.zone_label.lower() else f"wall_{max(1, len(session.wall_observations) + 1)}",
            ),
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        # Estimated cost for 2 vision calls + possible verification strip
        _record_stage_metric(
            session,
            "vision_extraction_and_ocr",
            elapsed_ms,
            0.0008 if has_any_vision_or_live_client(genai_client) else 0.0,
        )

        if frame_cal is not None and (session.calibration is None or frame_cal.confidence > session.calibration.confidence):
            session.calibration = frame_cal
            # Retroactively calibrate any earlier books/items that were uncalibrated
            for prev_bk in session.raw_books:
                if prev_bk.spine_height_cm == 0 and len(prev_bk.bbox_norm) == 4:
                    # Estimate from frame_cal pixel ratio as fallback
                    ymin, xmin, ymax, xmax = prev_bk.bbox_norm
                    prev_bk.spine_height_cm = round((ymax - ymin) / 1000.0 * h * frame_cal.cm_per_px_y, 2)
                    prev_bk.spine_thickness_cm = round((xmax - xmin) / 1000.0 * w * frame_cal.cm_per_px_x, 2)
                    prev_bk.scale_method = f"{frame_cal.scale_method} (propagated)"

        # Extract ceiling/floor lines for room surface area
        ceil_y, floor_y = detect_ceiling_floor_lines_cv(img)
        shelving_in_frame = [it for it in items if it.category == "shelving"]
        ref_box = shelving_in_frame[0].bbox_norm if shelving_in_frame else None
        ref_w_cm = shelving_in_frame[0].dimensions_cm.w if shelving_in_frame else 0.0
        ref_h_cm = shelving_in_frame[0].dimensions_cm.h if shelving_in_frame else 0.0

        session.wall_observations.append(
            SweepWallObservation(
                frame_ref=kf.frame_ref,
                timestamp_s=kf.timestamp_s,
                img_w=w,
                img_h=h,
                yaw_deg=kf.yaw_deg,
                pitch_deg=kf.pitch_deg,
                pan_dx_px=kf.pan_dx_px,
                calibration=frame_cal or session.calibration,
                wall_id_hint=kf.zone_label if "wall" in kf.zone_label.lower() else "",
                ceiling_y_norm=ceil_y,
                floor_y_norm=floor_y,
                ref_bbox_norm=ref_box,
                ref_width_cm=ref_w_cm,
                ref_height_cm=ref_h_cm,
            )
        )

        session.raw_books.extend(books)
        session.raw_items.extend(items)
        kf.processed = True
        refresh_live_inventory(session)

        return {
            "processed": True,
            "frame_ref": kf.frame_ref,
            "books_detected": len(books),
            "items_detected": len(items),
            "needs_art_confirmation": any(it.is_artwork_or_portrait and it.user_confirmed_print is None for it in items),
            "needs_scale_calibration": session.calibration is None,
        }


def apply_voice_override_action(session: SweepSession, action: str, target: str, value: str = "") -> dict[str, Any]:
    """Execute a live policyholder voice correction or metadata confirmation."""
    act = action.strip().lower()
    tgt = target.strip()
    val = value.strip()

    if act == "set_locale":
        loc = get_locale(tgt or session.country, val or None)
        session.country = loc.country_code
        session.currency = loc.currency
        return {"ok": True, "message": f"Locale set to {loc.country_name} ({loc.currency})."}

    if act == "set_shelf_width_cm":
        try:
            # Handle named bookcases like 'IKEA Billy' or numeric cm/inches
            low = (val or tgt).lower()
            if "billy" in low:
                width_cm = KNOWN_BOOKCASES_CM["ikea_billy_80"]["w"]
            elif "kallax" in low:
                width_cm = KNOWN_BOOKCASES_CM["ikea_kallax_4x4"]["w"]
            else:
                num = float("".join(ch for ch in (val or tgt) if ch.isdigit() or ch == "."))
                if "in" in low or "inch" in low:
                    num *= 2.54
                width_cm = num
            session.stated_shelf_widths_cm[tgt or "shelf_1"] = width_cm
            # Calibrate immediately against latest saved keyframe if possible
            if session.keyframes:
                latest_img = cv2.imread(str(session.keyframes[-1].abs_path))
                if latest_img is not None:
                    cal = calibrate_from_stated_shelf(latest_img, width_cm, frame_ref=session.keyframes[-1].frame_ref, label=tgt or "stated shelf")
                    if cal is not None:
                        session.calibration = cal
            return {"ok": True, "message": f"Recorded {width_cm:.1f} cm reference width for {tgt or 'shelf'}."}
        except Exception:
            return {"ok": False, "message": "Could not parse shelf width in cm."}

    if act in {"mark_first_edition", "mark_signed"}:
        session.book_overrides.append({"action": act, "target": tgt, "value": val})
        refresh_live_inventory(session)
        return {"ok": True, "message": f"Flagged '{tgt}' as {act.replace('mark_', '').replace('_', ' ')} for specialist appraisal."}

    if act == "exclude_shelf":
        session.excluded_shelves.add(tgt.lower())
        session.excluded_terms.add(tgt.lower())
        refresh_live_inventory(session)
        return {"ok": True, "message": f"Excluded '{tgt}' from claim inventory."}

    if act == "exclude_item":
        session.excluded_terms.add(tgt.lower())
        refresh_live_inventory(session)
        return {"ok": True, "message": f"Excluded item matching '{tgt}'."}

    if act in {"confirm_print", "confirm_original_art"}:
        is_print = act == "confirm_print"
        session.print_confirmations[tgt.lower() or "all"] = is_print
        refresh_live_inventory(session)
        msg = "Confirmed artwork is a print (eligible for retail replacement pricing)." if is_print else "Marked artwork as original — routed to specialist appraisal."
        return {"ok": True, "message": msg}

    return {"ok": False, "message": f"Unknown override action: {action}"}


async def finalize_sweep_packet(
    session: SweepSession,
    *,
    genai_client: Any = None,
) -> ClaimPacket:
    """Finish processing any remaining keyframes, price all items locally, audit, and export JSON/HTML/PDF."""
    t_total_start = time.monotonic()

    # 1. Process any un-processed saved keyframes
    for kf in session.keyframes:
        if not kf.processed:
            await process_keyframe_incremental(session, kf, genai_client=genai_client)

    refresh_live_inventory(session)

    # 2. Local market valuation (books + non-book items)
    t_price = time.monotonic()
    priced_books, priced_items = await price_inventory_batch(
        session.deduped_books,
        session.deduped_items,
        country=session.country,
        currency=session.currency,
        genai_client=genai_client,
    )
    price_ms = (time.monotonic() - t_price) * 1000.0
    search_calls = sum(1 for b in priced_books if b.status == "identified") + sum(
        1 for it in priced_items if not (it.is_artwork_or_portrait and it.user_confirmed_print is not True)
    )
    _record_stage_metric(
        session,
        "local_market_pricing",
        price_ms,
        search_calls * 0.0005 if has_any_vision_or_live_client(genai_client) else 0.0,
    )

    # 3. Room surface area computation
    t_geo = time.monotonic()
    room = compute_room_geometry(
        session.wall_observations,
        priced_items,
        fallback_calibration=session.calibration,
    )
    _record_stage_metric(session, "room_surface_geometry", (time.monotonic() - t_geo) * 1000.0, 0.0)

    p_status = detect_provider_status()
    duration_s = round(max(0.0, time.monotonic() - session.started_monotonic), 1)
    stage_metrics = [
        StageMetrics(
            stage=st,
            latency_ms=round(sum(times), 1),
            estimated_cost_usd=round(session.stage_costs_usd.get(st, 0.0), 5),
            details=f"{len(times)} call(s)",
        )
        for st, times in session.stage_timings.items()
    ]
    # Add estimated live audio/video session cost (~$0.03/min estimate for reference)
    live_cost = round((duration_s / 60.0) * 0.03, 5) if has_any_vision_or_live_client(genai_client) else 0.0
    stage_metrics.insert(
        0,
        StageMetrics(
            stage=f"{p_status.provider}_live_voice_vision" if p_status.has_key else "live_voice_vision",
            latency_ms=round(duration_s * 1000.0, 1),
            estimated_cost_usd=live_cost,
            details=f"Active sweep duration {duration_s:.1f}s ({p_status.live_mode})",
        ),
    )

    packet = ClaimPacket(
        sweep=SweepMetadata(
            id=session.session_id,
            captured_at=session.captured_at,
            device=session.device,
            duration_s=duration_s,
            country=session.country,
            currency=session.currency,
            live_model=session.live_model or (f"{p_status.provider}:{p_status.realtime_model}" if p_status.has_key else ""),
            vision_model=f"{p_status.provider}:{p_status.vision_model}" if p_status.has_key else "",
        ),
        room=room,
        books=priced_books,
        items=priced_items,
        stage_metrics=stage_metrics,
        total_estimated_cost_usd=round(sum(m.estimated_cost_usd for m in stage_metrics), 5),
        total_processing_s=round(time.monotonic() - t_total_start, 2),
        assumptions=[
            "Standard book format trim sizes used ONLY when ISBN catalog lacked physical_dimensions and no fiducial marker was present.",
            "Gross wall area = perimeter * ceiling_height; door/window openings are not subtracted unless specified.",
            "Prices reflect online local retail / used marketplace listings retrieved at packet generation time.",
        ],
    )

    # 4. Deterministic totals + anti-hallucination guard + independent checker audit
    enforce_price_integrity_and_compute_totals(packet)
    run_independent_auditor(packet)

    # 5. Export JSON, RISD HTML, and RISD PDF
    save_packet_bundle(packet, session.session_dir)
    session.final_packet = packet
    session.deduped_books = packet.books
    session.deduped_items = packet.items
    session.room = packet.room
    return packet
