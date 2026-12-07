"""CLI runner for offline video/frames sweep evaluation, ground-truth pass-bar scoring, and multi-country comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
from rapidfuzz import fuzz

from app.agent_orchestrator import (
    SweepSession,
    apply_voice_override_action,
    finalize_sweep_packet,
    ingest_incoming_frame,
    process_keyframe_incremental,
)
from app.llm_provider import detect_provider_status
from app.pricing import price_book
from app.schemas import BookRecord, ClaimPacket


def _make_genai_client():
    st = detect_provider_status()
    if st.provider != "gemini" or not st.has_key:
        return None
    if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    from google import genai

    return genai.Client()


async def run_sweep_from_frames(
    frames_or_video: Path,
    *,
    country: str = "US",
    currency: str = "USD",
    shelf_width_cm: float | None = None,
    output_dir: Path | None = None,
    sample_fps: float = 0.75,
) -> ClaimPacket:
    """Replay a recorded video (.mp4/.mov) or folder of frames through the exact same pipeline."""
    sid = f"eval_{uuid.uuid4().hex[:8]}"
    session = SweepSession(session_id=sid, owner="cli", country=country, currency=currency, device="recorded-sweep")
    if shelf_width_cm:
        apply_voice_override_action(session, "set_shelf_width_cm", "shelf_1", str(shelf_width_cm))

    client = _make_genai_client()

    if frames_or_video.is_dir():
        img_paths = sorted([p for p in frames_or_video.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        for idx, p in enumerate(img_paths):
            raw = p.read_bytes()
            if p.suffix.lower() == ".png":
                img = cv2.imread(str(p))
                ok, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                raw = jpg.tobytes() if ok else raw
            _, kf = await ingest_incoming_frame(session, raw, high_res=True, zone_label=f"frame_{idx + 1}", force_save=True)
            if kf is not None:
                await process_keyframe_incremental(session, kf, genai_client=client)
    else:
        cap = cv2.VideoCapture(str(frames_or_video))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {frames_or_video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / max(0.2, sample_fps))))
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok:
                    _, kf = await ingest_incoming_frame(session, jpg.tobytes(), high_res=False)
                    if kf is not None:
                        await process_keyframe_incremental(session, kf, genai_client=client)
            frame_idx += 1
        cap.release()

    packet = await finalize_sweep_packet(session, genai_client=client)
    if output_dir is not None:
        from app.packet import save_packet_bundle

        save_packet_bundle(packet, output_dir)
    return packet


def score_against_ground_truth(packet: ClaimPacket, gt: dict[str, Any]) -> dict[str, Any]:
    """Score a ClaimPacket against ground truth and evaluate all 8 assignment pass bars."""
    true_count = int(gt.get("true_book_count", 0))
    pred_count = packet.totals.book_count
    count_err_pct = abs(pred_count - true_count) / max(1, true_count) * 100.0

    # Title ID matching against human-legible spines
    legible_titles = [str(t) for t in gt.get("legible_titles", [])]
    matched_titles = 0
    for lt in legible_titles:
        if any(fuzz.token_set_ratio(lt.lower(), b.title.lower()) >= 75 for b in packet.books if b.status == "identified" and b.title):
            matched_titles += 1
    title_recall_pct = (matched_titles / max(1, len(legible_titles))) * 100.0 if legible_titles else 0.0

    # Confidently wrong check (identified books with confidence >= 0.7 not matching any ground-truth title)
    all_gt_titles = [str(t).lower() for t in (gt.get("all_titles") or legible_titles)]
    confidently_wrong = 0
    identified_books = [b for b in packet.books if b.status == "identified" and b.title]
    for b in identified_books:
        if b.id_confidence >= 0.70 and all_gt_titles:
            if not any(fuzz.token_set_ratio(b.title.lower(), gt_t) >= 72 for gt_t in all_gt_titles):
                confidently_wrong += 1
    conf_wrong_pct = (confidently_wrong / max(1, len(identified_books))) * 100.0 if identified_books else 0.0

    # Spine dimension error on sample of 20
    dim_errors: list[float] = []
    for sample in gt.get("spine_dimensions_sample", []):
        target_title = str(sample.get("title") or "").lower()
        match = next(
            (b for b in packet.books if b.title and fuzz.token_set_ratio(target_title, b.title.lower()) >= 75),
            None,
        )
        if match and match.spine_height_cm > 0 and float(sample.get("height_cm", 0)) > 0:
            h_err = abs(match.spine_height_cm - float(sample["height_cm"])) / float(sample["height_cm"]) * 100.0
            dim_errors.append(h_err)
    mean_dim_err = sum(dim_errors) / len(dim_errors) if dim_errors else 100.0

    # Book price accuracy on sample of 15
    price_errors: list[float] = []
    for ps in gt.get("book_prices_sample", []):
        target_title = str(ps.get("title") or "").lower()
        match = next(
            (b for b in packet.books if b.title and fuzz.token_set_ratio(target_title, b.title.lower()) >= 75),
            None,
        )
        gt_price = float(ps.get("replacement_cost") or 0)
        if match and (match.replacement_cost.amount or 0) > 0 and gt_price > 0:
            p_err = abs(float(match.replacement_cost.amount) - gt_price) / gt_price * 100.0
            price_errors.append(p_err)
    within_25_pct = (sum(1 for e in price_errors if e <= 25.0) / len(price_errors) * 100.0) if price_errors else 0.0

    # Non-book items recall
    gt_items = gt.get("non_book_items", [])
    items_matched = 0
    for gi in gt_items:
        cat = str(gi.get("category") or "").lower()
        desc = str(gi.get("description") or "").lower()
        if any(
            it.category.lower() == cat and (not desc or fuzz.token_set_ratio(desc, it.description.lower()) >= 55)
            for it in packet.items
        ):
            items_matched += 1
    items_recall_pct = (items_matched / max(1, len(gt_items))) * 100.0 if gt_items else 0.0

    # Floor & wall area errors
    gt_floor = float(gt.get("floor_area_m2") or 0)
    gt_wall = float(gt.get("wall_area_m2") or 0)
    floor_err_pct = abs(packet.room.floor_area_m2 - gt_floor) / gt_floor * 100.0 if gt_floor > 0 else 100.0
    wall_err_pct = abs(packet.room.wall_area_m2 - gt_wall) / gt_wall * 100.0 if gt_wall > 0 else 100.0

    return {
        "book_count": {"predicted": pred_count, "ground_truth": true_count, "error_pct": round(count_err_pct, 2), "pass": count_err_pct <= 5.0},
        "title_id": {"recall_pct": round(title_recall_pct, 1), "confidently_wrong_pct": round(conf_wrong_pct, 2), "pass": title_recall_pct >= 70.0 and conf_wrong_pct <= 3.0},
        "spine_dimensions": {"mean_error_pct": round(mean_dim_err, 2), "matched_samples": len(dim_errors), "pass": bool(dim_errors) and mean_dim_err <= 15.0},
        "book_prices": {"within_25pct_rate": round(within_25_pct, 1), "matched_samples": len(price_errors), "pass": bool(price_errors) and within_25_pct >= 75.0},
        "non_book_items": {"recall_pct": round(items_recall_pct, 1), "pass": items_recall_pct >= 80.0},
        "floor_area": {"predicted_m2": packet.room.floor_area_m2, "ground_truth_m2": gt_floor, "error_pct": round(floor_err_pct, 2), "pass": floor_err_pct <= 10.0},
        "wall_area": {"predicted_m2": packet.room.wall_area_m2, "ground_truth_m2": gt_wall, "error_pct": round(wall_err_pct, 2), "pass": wall_err_pct <= 15.0},
        "time_to_packet": {"processing_s": packet.total_processing_s, "pass": packet.total_processing_s < 300.0},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Library Contents Claim Agent CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("evaluate", help="Replay a recorded video or directory of frames into a ClaimPacket")
    p_eval.add_argument("--input", required=True, type=Path, help="Video file or directory of JPEG/PNG keyframes")
    p_eval.add_argument("--country", default="US")
    p_eval.add_argument("--currency", default="USD")
    p_eval.add_argument("--shelf-width-cm", type=float, default=None)
    p_eval.add_argument("--output-dir", type=Path, default=Path("data/cli_output"))
    p_eval.add_argument("--ground-truth", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "evaluate":
        packet = asyncio.run(
            run_sweep_from_frames(
                args.input,
                country=args.country,
                currency=args.currency,
                shelf_width_cm=args.shelf_width_cm,
                output_dir=args.output_dir,
            )
        )
        print(f"Exported packet to {args.output_dir}")
        if args.ground_truth and args.ground_truth.exists():
            gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))
            score = score_against_ground_truth(packet, gt)
            print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
