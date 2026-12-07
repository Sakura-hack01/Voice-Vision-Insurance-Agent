"""Non-book room contents detection, calibrated metric sizing, and art/portrait appraisal gating."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app.calibration import MetricCalibration, measure_bbox_metric
from app.config import KNOWN_BOOKCASES_CM, get_model_settings
from app.schemas import DimensionsCm, NonBookItem

VALID_CATEGORIES = {
    "shelving",
    "furniture",
    "coffee_machine",
    "lamp",
    "portrait_art",
    "rug",
    "electronics",
    "decor",
    "other",
}

# Conservative depth priors in cm ONLY when depth cannot be seen head-on in 2D wall views
CATEGORY_DEFAULT_DEPTH_CM = {
    "shelving": 28.0,
    "portrait_art": 3.5,
    "rug": 1.2,
    "lamp": 25.0,
    "coffee_machine": 28.0,
    "electronics": 18.0,
    "furniture": 55.0,
    "decor": 15.0,
    "other": 20.0,
}


class DetectedItemRaw(BaseModel):
    category: str = "other"
    description: str = ""
    brand_model: str = ""
    material: str = ""
    bbox_norm: list[int] = Field(default_factory=list)  # [ymin, xmin, ymax, xmax]
    estimated_depth_cm: float = 0.0
    is_artwork_or_portrait: bool = False
    wall_id: str = "wall_1"
    confidence: float = 0.0


class FrameItemsExtraction(BaseModel):
    wall_id: str = "wall_1"
    items: list[DetectedItemRaw] = Field(default_factory=list)


def _normalize_category(cat: str) -> str:
    c = (cat or "").strip().lower().replace(" ", "_").replace("-", "_")
    if c in VALID_CATEGORIES:
        return c
    if "shelf" in c or "bookcase" in c:
        return "shelving"
    if "art" in c or "portrait" in c or "painting" in c or "print" in c or "frame" in c:
        return "portrait_art"
    if "coffee" in c or "espresso" in c:
        return "coffee_machine"
    if "lamp" in c or "light" in c:
        return "lamp"
    if "rug" in c or "carpet" in c:
        return "rug"
    if "chair" in c or "desk" in c or "table" in c or "sofa" in c or "cabinet" in c:
        return "furniture"
    if "tv" in c or "monitor" in c or "speaker" in c or "laptop" in c or "printer" in c:
        return "electronics"
    if "vase" in c or "clock" in c or "plant" in c or "sculpture" in c or "decor" in c:
        return "decor"
    return "other"


async def extract_items_from_frame(
    img_bgr: np.ndarray,
    frame_ref: str,
    *,
    genai_client: Any = None,
    calibration: Optional[MetricCalibration] = None,
    wall_id_hint: str = "wall_1",
) -> list[NonBookItem]:
    """Detect all non-book contents in a frame and measure their w/h/d in cm using calibrated scale."""
    h, w = img_bgr.shape[:2]
    settings = get_model_settings()

    extraction = FrameItemsExtraction(wall_id=wall_id_hint)
    if genai_client is not None:
        from google.genai import types

        ok, jpg = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_QUALITY), 90])
        if ok:
            prompt = (
                "Detect EVERY non-book item visible in this room frame. Do NOT list individual books.\n"
                "Categories allowed: shelving, furniture, coffee_machine, lamp, portrait_art, rug, electronics, decor, other.\n"
                "Rules:\n"
                "- Include every bookcase/shelving unit as category='shelving' with tight bbox_norm [ymin,xmin,ymax,xmax] 0..1000.\n"
                "- For portrait_art (paintings, framed portraits, framed art, sculptures), set is_artwork_or_portrait=true.\n"
                "- Record brand_model ONLY if a logo, nameplate, or unmistakable model (e.g. 'IKEA Billy', 'Breville Barista Express') is clearly legible; otherwise ''.\n"
                "- Record visible material (e.g. 'solid oak', 'brushed brass', 'woven wool', 'matte ceramic').\n"
                "- Leave estimated_depth_cm=0 unless depth is clearly visible in 3/4 view.\n"
            )
            try:
                resp = await asyncio.wait_for(
                    genai_client.aio.models.generate_content(
                        model=str(settings["vision_model"]),
                        contents=[
                            types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg"),
                            types.Part(text=prompt),
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=FrameItemsExtraction,
                            temperature=0.1,
                        ),
                    ),
                    40,
                )
                extraction = FrameItemsExtraction.model_validate_json(resp.text)
            except Exception:
                extraction = FrameItemsExtraction(wall_id=wall_id_hint)

    results: list[NonBookItem] = []
    for idx, raw in enumerate(extraction.items):
        cat = _normalize_category(raw.category)
        is_art = bool(raw.is_artwork_or_portrait or cat == "portrait_art")

        w_cm, h_cm, d_cm = 0.0, 0.0, 0.0
        if calibration is not None and len(raw.bbox_norm) == 4:
            # Measure planar width and height directly from calibrated scale
            measured_h, measured_w = measure_bbox_metric(raw.bbox_norm, w, h, calibration, "vertical")
            w_cm = round(measured_w, 1)
            h_cm = round(measured_h, 1)
            if raw.estimated_depth_cm > 0:
                d_cm = round(float(raw.estimated_depth_cm), 1)
            elif cat == "shelving" and "billy" in raw.brand_model.lower():
                d_cm = KNOWN_BOOKCASES_CM["ikea_billy_80"]["d"]
            else:
                d_cm = CATEGORY_DEFAULT_DEPTH_CM.get(cat, 20.0)

        status = "needs_appraisal" if is_art else ("priced" if raw.brand_model.strip() else "range")
        results.append(
            NonBookItem(
                id=f"item_{wall_id_hint}_{idx + 1:02d}",
                category=cat,
                description=raw.description.strip() or cat.replace("_", " "),
                brand_model=raw.brand_model.strip(),
                frame_ref=frame_ref,
                dimensions_cm=DimensionsCm(w=w_cm, h=h_cm, d=d_cm),
                status=status,
                confidence=round(float(raw.confidence), 3),
                material=raw.material.strip(),
                is_artwork_or_portrait=is_art,
                wall_id=raw.wall_id or wall_id_hint,
                bbox_norm=raw.bbox_norm,
            )
        )
    return results


def _item_key(item: NonBookItem) -> str:
    txt = f"{item.category} {item.brand_model} {item.description}"
    return re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()


def deduplicate_items(observations: list[NonBookItem]) -> list[NonBookItem]:
    """Merge duplicate non-book items seen across overlapping frames."""
    merged: list[NonBookItem] = []
    for obs in observations:
        if obs.excluded_by_user:
            continue
        obs_k = _item_key(obs)
        matched_idx: Optional[int] = None
        for idx, ex in enumerate(merged):
            if ex.category != obs.category:
                continue
            # Match strongly if brand_model matches or description matches on same/adjacent wall
            sim = fuzz.token_sort_ratio(obs_k, _item_key(ex))
            same_brand = bool(obs.brand_model and ex.brand_model and fuzz.ratio(obs.brand_model.lower(), ex.brand_model.lower()) >= 85)
            if same_brand or sim >= 78:
                matched_idx = idx
                break

        if matched_idx is None:
            merged.append(obs.model_copy(deep=True))
        else:
            cur = merged[matched_idx]
            if obs.confidence > cur.confidence or (cur.dimensions_cm.w == 0 and obs.dimensions_cm.w > 0):
                winner = obs.model_copy(deep=True)
                winner.user_confirmed_print = cur.user_confirmed_print if cur.user_confirmed_print is not None else winner.user_confirmed_print
                if winner.is_artwork_or_portrait and winner.user_confirmed_print is not True:
                    winner.status = "needs_appraisal"
                merged[matched_idx] = winner

    for idx, item in enumerate(merged, start=1):
        item.id = f"item_{idx:03d}"
    return merged
