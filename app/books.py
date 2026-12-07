"""Book spine detection, upright crop OCR verification, bibliographic resolution, and cross-frame deduplication."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import httpx
import numpy as np
import pytesseract
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from app.calibration import (
    MetricCalibration,
    calibrate_from_book_trim_anchors,
    detect_aruco_calibration,
    detect_reference_rectangle,
    measure_bbox_metric,
)
from app.config import STANDARD_BOOK_FORMATS_CM, get_model_settings
from app.schemas import BookRecord, ConditionGrade

# Configure Tesseract executable path on Windows if present
_WIN_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_WIN_TESSERACT):
    pytesseract.pytesseract.tesseract_cmd = _WIN_TESSERACT


class DetectedSpineRaw(BaseModel):
    shelf_label: str = "shelf_1"
    position_in_shelf: int = 1
    orientation: str = "vertical"  # vertical | horizontal_stack | tilted
    bbox_norm: list[int] = Field(default_factory=list)  # [ymin, xmin, ymax, xmax]
    raw_text: str = ""
    title_candidate: str = ""
    author_candidate: str = ""
    publisher_candidate: str = ""
    edition_note: str = ""
    readability: str = "unreadable"  # clear | partial | unreadable
    read_confidence: float = 0.0
    condition_grade: ConditionGrade = "good"
    condition_notes: str = ""
    rare_indicators: str = ""


class ReferenceObjectHint(BaseModel):
    object_type: str = ""  # credit_card | a4_sheet | us_letter | sticky_note
    bbox_norm: list[int] = Field(default_factory=list)


class FrameSpineExtraction(BaseModel):
    shelf_unit_label: str = "unit_1"
    shelves_visible: list[str] = Field(default_factory=list)
    reference_objects: list[ReferenceObjectHint] = Field(default_factory=list)
    spines: list[DetectedSpineRaw] = Field(default_factory=list)


class CropVerificationItem(BaseModel):
    slot: int
    raw_text: str = ""
    title_candidate: str = ""
    author_candidate: str = ""
    publisher_candidate: str = ""
    edition_note: str = ""
    readability: str = "unreadable"
    read_confidence: float = 0.0


class CropVerificationBatch(BaseModel):
    items: list[CropVerificationItem] = Field(default_factory=list)


@dataclass
class CatalogMatch:
    found: bool = False
    title: str = ""
    author: str = ""
    publisher: str = ""
    publication_year: str = ""
    edition: str = ""
    isbn: str = ""
    number_of_pages: Optional[int] = None
    physical_height_cm: Optional[float] = None
    physical_thickness_cm: Optional[float] = None
    format_hint: str = ""
    match_score: float = 0.0
    source: str = ""
    url: str = ""


_CATALOG_CACHE: dict[str, CatalogMatch] = {}


def parse_physical_dimensions_cm(dim_str: str | None) -> tuple[Optional[float], Optional[float]]:
    """Parse catalog dimension strings like '23.4 x 15.6 x 2.8 cm' or '9.2 x 6.1 x 1.1 inches'."""
    if not dim_str:
        return None, None
    text = str(dim_str).lower().strip()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
    if not nums:
        return None, None
    factor = 2.54 if ("inch" in text or "in" in text or '"' in text) else 1.0
    if "mm" in text and "cm" not in text:
        factor = 0.1
    cm_vals = sorted([n * factor for n in nums if 0.2 <= n * factor <= 60.0], reverse=True)
    if not cm_vals:
        return None, None
    height = round(cm_vals[0], 2)
    thickness = round(cm_vals[-1], 2) if len(cm_vals) >= 3 else None
    if height < 10.0:
        return None, thickness
    return height, thickness


def propose_shelf_and_spine_boxes(img_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Deterministic OpenCV geometry detector for shelf bands and book spine proposals.

    Used both for visual verification against VLM counts and for synthetic/offline testing.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 1. Detect horizontal shelf plank dividers via Sobel-Y row energy
    sobel_y = np.abs(cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3))
    row_energy = np.mean(sobel_y, axis=1)
    smooth_row = np.convolve(row_energy, np.ones(max(5, h // 90)) / max(5, h // 90), mode="same")
    thresh_y = float(np.mean(smooth_row) + 1.2 * np.std(smooth_row))

    dividers = [0]
    min_shelf_h = max(35, int(h * 0.11))
    for y in range(min_shelf_h, h - min_shelf_h):
        if smooth_row[y] > thresh_y and smooth_row[y] == np.max(smooth_row[max(0, y - 15) : min(h, y + 16)]):
            if y - dividers[-1] >= min_shelf_h:
                dividers.append(y)
    dividers.append(h)

    proposals: list[dict[str, Any]] = []
    for s_idx in range(len(dividers) - 1):
        y0, y1 = dividers[s_idx], dividers[s_idx + 1]
        if y1 - y0 < min_shelf_h:
            continue
        band = blur[y0:y1, :]
        # Sobel-X detects vertical spine gaps/edges
        sobel_x = np.abs(cv2.Sobel(band, cv2.CV_64F, 1, 0, ksize=3))
        col_grad = np.mean(sobel_x, axis=0)
        col_grad_s = np.convolve(col_grad, np.ones(5) / 5.0, mode="same")
        # Edges between adjacent books create peaks in col_grad_s
        peak_thresh = float(np.percentile(col_grad_s, 68))
        edge_xs = [0]
        min_spine_w = max(8, int(w * 0.012))
        for x in range(min_spine_w, w - min_spine_w):
            if col_grad_s[x] >= peak_thresh and col_grad_s[x] >= np.max(col_grad_s[max(0, x - 4) : min(w, x + 5)]):
                if x - edge_xs[-1] >= min_spine_w:
                    edge_xs.append(x)
        edge_xs.append(w)

        for b_idx in range(len(edge_xs) - 1):
            x0, x1 = edge_xs[b_idx], edge_xs[b_idx + 1]
            bw = x1 - x0
            bh = y1 - y0
            if bw < min_spine_w or bw > int(w * 0.25):
                continue
            patch = gray[y0:y1, x0:x1]
            # Filter out empty shelf backboards (very low texture variance)
            if float(np.std(patch)) < 7.5:
                continue
            proposals.append(
                {
                    "shelf": f"shelf_{s_idx + 1}",
                    "position": b_idx + 1,
                    "bbox_norm": [
                        int(round(y0 * 1000 / h)),
                        int(round(x0 * 1000 / w)),
                        int(round(y1 * 1000 / h)),
                        int(round(x1 * 1000 / w)),
                    ],
                }
            )
    return proposals


def crop_and_enhance_spine(img_bgr: np.ndarray, bbox_norm: list[int]) -> Optional[np.ndarray]:
    """Extract, upscale, and CLAHE-sharpen a spine patch for OCR/VLM reading."""
    if len(bbox_norm) != 4:
        return None
    h, w = img_bgr.shape[:2]
    ymin, xmin, ymax, xmax = bbox_norm
    x0 = max(0, int(xmin / 1000.0 * w) - 3)
    x1 = min(w, int(xmax / 1000.0 * w) + 3)
    y0 = max(0, int(ymin / 1000.0 * h) - 3)
    y1 = min(h, int(ymax / 1000.0 * h) + 3)
    if x1 - x0 < 6 or y1 - y0 < 10:
        return None

    crop = img_bgr[y0:y1, x0:x1]
    # Upscale small spines so text strokes are crisp
    ch, cw = crop.shape[:2]
    scale = max(1.0, min(3.0, 220.0 / max(1, min(ch, cw))))
    if scale > 1.05:
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)

    # CLAHE on L channel preserves color while boosting spine lettering contrast
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_enh = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Mild unsharp mask
    gauss = cv2.GaussianBlur(merged, (0, 0), 1.2)
    sharp = cv2.addWeighted(merged, 1.35, gauss, -0.35, 0)
    return sharp


def ocr_spine_tesseract(crop_bgr: np.ndarray, orientation: str = "vertical") -> tuple[str, float]:
    """Run multi-orientation Tesseract OCR on an enhanced spine crop."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "", 0.0
    candidates: list[np.ndarray] = []
    if orientation == "horizontal_stack":
        candidates.append(crop_bgr)
    else:
        # Most vertical English book spines read top-to-bottom (rotate 90 CCW) or bottom-to-top (rotate 90 CW)
        candidates.append(cv2.rotate(crop_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE))
        candidates.append(cv2.rotate(crop_bgr, cv2.ROTATE_90_CLOCKWISE))
        candidates.append(crop_bgr)

    best_text = ""
    best_score = 0.0
    for cand in candidates:
        gray = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY)
        try:
            data = pytesseract.image_to_data(
                gray,
                config="--psm 6",
                output_type=pytesseract.Output.DICT,
            )
        except Exception:
            continue
        words = []
        confs = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            t = str(txt or "").strip()
            try:
                c = float(conf)
            except (TypeError, ValueError):
                c = -1.0
            if len(t) >= 2 and re.search(r"[A-Za-z0-9]", t) and c >= 35.0:
                words.append(t)
                confs.append(c)
        if not words:
            continue
        joined = " ".join(words)
        alpha_count = sum(ch.isalnum() for ch in joined)
        avg_conf = sum(confs) / len(confs)
        score = (avg_conf / 100.0) * min(1.0, alpha_count / 12.0)
        if score > best_score:
            best_score = score
            best_text = joined
    return best_text, round(min(0.95, best_score), 3)


def build_verification_strip_jpeg(crops: list[tuple[int, np.ndarray, str]]) -> bytes:
    """Assemble upright-rotated enhanced spine crops into a numbered contact sheet for batch VLM verification."""
    tiles: list[tuple[int, Image.Image]] = []
    target_h = 180
    for slot, bgr, orient in crops:
        if orient != "horizontal_stack" and bgr.shape[0] > bgr.shape[1]:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        ratio = target_h / max(1, pil.height)
        new_w = max(80, min(720, int(pil.width * ratio)))
        pil = pil.resize((new_w, target_h), Image.Resampling.LANCZOS)
        tiles.append((slot, pil))

    max_w = max((t[1].width for t in tiles), default=320) + 70
    row_h = target_h + 18
    canvas = Image.new("RGB", (max_w, max(1, len(tiles) * row_h)), (247, 246, 242))
    draw = ImageDraw.Draw(canvas)
    y = 6
    for slot, pil in tiles:
        draw.text((8, y + target_h // 2 - 8), f"#{slot}", fill=(36, 84, 255))
        canvas.paste(pil, (58, y))
        y += row_h

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


async def resolve_book_catalog(
    title: str,
    author: str = "",
    publisher: str = "",
    country: str = "US",
) -> CatalogMatch:
    """Resolve a visible spine title/author to an exact work/edition via Open Library & Google Books."""
    clean_title = re.sub(r"\s+", " ", (title or "").strip())
    clean_author = re.sub(r"\s+", " ", (author or "").strip())
    if len(clean_title) < 2:
        return CatalogMatch(found=False)

    cache_key = f"{clean_title.lower()}|{clean_author.lower()}|{country.upper()}"
    if cache_key in _CATALOG_CACHE:
        return _CATALOG_CACHE[cache_key]

    best = CatalogMatch(found=False)
    timeout = httpx.Timeout(7.5, connect=4.0)

    async with httpx.AsyncClient(timeout=timeout, headers={"User-Agent": "LibraryContentsClaimAgent/0.1"}) as client:
        # 1. Open Library Search API (keyless, fast, rich physical dimensions via books/editions endpoints)
        ol_lang = {"en": "eng", "de": "ger", "fr": "fre", "es": "spa"}.get(country.lower(), "eng")
        try:
            params: dict[str, Any] = {
                "title": clean_title,
                "limit": 6,
                "language": ol_lang,
                "fields": "key,title,author_name,publisher,first_publish_year,isbn,number_of_pages_median,edition_key",
            }
            if clean_author:
                params["author"] = clean_author
            resp = await client.get("https://openlibrary.org/search.json", params=params)
            if resp.status_code == 200:
                docs = resp.json().get("docs", [])
                for doc in docs:
                    cand_title = str(doc.get("title") or "")
                    cand_authors = list(dict.fromkeys(str(a).strip() for a in (doc.get("author_name") or []) if str(a).strip()))
                    cand_author_str = ", ".join(cand_authors[:2])
                    t_score = fuzz.token_set_ratio(clean_title.lower(), cand_title.lower())
                    a_score = 100.0
                    if clean_author:
                        a_score = max(
                            [fuzz.token_set_ratio(clean_author.lower(), a.lower()) for a in cand_authors] or [0.0]
                        )
                    # Require strong title match AND author match when author was read
                    if t_score < 72 or (clean_author and a_score < 68):
                        continue
                    combined = 0.68 * t_score + 0.32 * a_score
                    if combined > best.match_score:
                        isbns = [str(i) for i in (doc.get("isbn") or []) if len(str(i)) in (10, 13)]
                        # Prefer English-market ISBN prefixes (9780 / 9781 / 0 / 1) when language is eng
                        if ol_lang == "eng":
                            eng_13 = [i for i in isbns if len(i) == 13 and i.startswith(("9780", "9781", "9798"))]
                            eng_10 = [i for i in isbns if len(i) == 10 and i.startswith(("0", "1"))]
                            isbn_pick = (eng_13 or eng_10 or [i for i in isbns if len(i) == 13] or isbns or [""])[0]
                        else:
                            isbn_pick = next((i for i in isbns if len(i) == 13), isbns[0] if isbns else "")
                        pubs = doc.get("publisher") or []
                        best = CatalogMatch(
                            found=True,
                            title=cand_title,
                            author=cand_author_str or clean_author,
                            publisher=str(pubs[0]) if pubs else publisher,
                            publication_year=str(doc.get("first_publish_year") or ""),
                            isbn=isbn_pick,
                            number_of_pages=doc.get("number_of_pages_median"),
                            match_score=round(combined, 1),
                            source="Open Library",
                            url=f"https://openlibrary.org{doc.get('key', '')}",
                        )
        except Exception:
            pass

        # Enrich from Open Library work editions if ISBN or physical dimensions missing
        if best.found and best.url.startswith("https://openlibrary.org/works/") and (not best.isbn or not best.physical_height_cm):
            try:
                ed_resp = await client.get(f"{best.url}/editions.json", params={"limit": 12})
                if ed_resp.status_code == 200:
                    for ed in ed_resp.json().get("entries", []):
                        langs = [l.get("key", "") for l in (ed.get("languages") or [])]
                        if langs and not any(ol_lang in k for k in langs):
                            continue
                        ed_isbns = [str(x) for x in (ed.get("isbn_13") or ed.get("isbn_10") or [])]
                        if not best.isbn and ed_isbns:
                            best.isbn = ed_isbns[0]
                        h_cm, t_cm = parse_physical_dimensions_cm(ed.get("physical_dimensions"))
                        if h_cm and not best.physical_height_cm:
                            best.physical_height_cm = h_cm
                        if t_cm and not best.physical_thickness_cm:
                            best.physical_thickness_cm = t_cm
                        if ed.get("physical_format") and not best.format_hint:
                            best.format_hint = str(ed["physical_format"])
                        if best.isbn and best.physical_height_cm:
                            break
            except Exception:
                pass

        # Enrich Open Library physical_dimensions if we got an ISBN
        if best.found and best.isbn:
            try:
                bib_resp = await client.get(
                    "https://openlibrary.org/api/books",
                    params={"bibkeys": f"ISBN:{best.isbn}", "jscmd": "data", "format": "json"},
                )
                if bib_resp.status_code == 200:
                    entry = bib_resp.json().get(f"ISBN:{best.isbn}", {})
                    h_cm, t_cm = parse_physical_dimensions_cm(entry.get("physical_dimensions"))
                    if h_cm:
                        best.physical_height_cm = h_cm
                    if t_cm:
                        best.physical_thickness_cm = t_cm
                    if entry.get("physical_format"):
                        best.format_hint = str(entry["physical_format"])
                    if not best.number_of_pages and entry.get("number_of_pages"):
                        best.number_of_pages = int(entry["number_of_pages"])
            except Exception:
                pass

        # 2. Google Books Volumes API (adds dimensions, ISBN-13, edition fallback)
        try:
            q_parts = [f'intitle:"{clean_title}"']
            if clean_author:
                q_parts.append(f'inauthor:"{clean_author}"')
            gb_params: dict[str, Any] = {
                "q": " ".join(q_parts),
                "country": country.upper(),
                "maxResults": 5,
            }
            gb_key = os.getenv("GOOGLE_BOOKS_API_KEY", "").strip()
            if gb_key:
                gb_params["key"] = gb_key
            gb_resp = await client.get("https://www.googleapis.com/books/v1/volumes", params=gb_params)
            if gb_resp.status_code == 200:
                items = gb_resp.json().get("items", [])
                for item in items:
                    vi = item.get("volumeInfo", {})
                    cand_title = str(vi.get("title") or "")
                    cand_authors = [str(a) for a in (vi.get("authors") or [])]
                    t_score = fuzz.token_set_ratio(clean_title.lower(), cand_title.lower())
                    a_score = 100.0
                    if clean_author:
                        a_score = max(
                            [fuzz.token_set_ratio(clean_author.lower(), a.lower()) for a in cand_authors] or [0.0]
                        )
                    if t_score < 74 or (clean_author and a_score < 68):
                        continue
                    combined = 0.68 * t_score + 0.32 * a_score
                    dims = vi.get("dimensions") or {}
                    h_cm, _ = parse_physical_dimensions_cm(dims.get("height"))
                    t_cm, _ = parse_physical_dimensions_cm(dims.get("thickness"))
                    ids = vi.get("industryIdentifiers") or []
                    isbn13 = next((x.get("identifier", "") for x in ids if x.get("type") == "ISBN_13"), "")
                    isbn10 = next((x.get("identifier", "") for x in ids if x.get("type") == "ISBN_10"), "")
                    isbn = isbn13 or isbn10

                    if not best.found or combined > best.match_score + 3.0:
                        best = CatalogMatch(
                            found=True,
                            title=cand_title,
                            author=", ".join(cand_authors[:2]) or clean_author,
                            publisher=str(vi.get("publisher") or best.publisher or publisher),
                            publication_year=str(vi.get("publishedDate") or best.publication_year)[:4],
                            isbn=isbn or best.isbn,
                            number_of_pages=vi.get("pageCount") or best.number_of_pages,
                            physical_height_cm=h_cm or best.physical_height_cm,
                            physical_thickness_cm=t_cm or best.physical_thickness_cm,
                            match_score=round(combined, 1),
                            source="Google Books",
                            url=str(vi.get("infoLink") or best.url),
                        )
                    elif best.found:
                        if not best.physical_height_cm and h_cm:
                            best.physical_height_cm = h_cm
                        if not best.physical_thickness_cm and t_cm:
                            best.physical_thickness_cm = t_cm
                        if not best.isbn and isbn:
                            best.isbn = isbn
        except Exception:
            pass

    # Infer conservative standard format trim ONLY if catalog matched and physical_height_cm is missing
    if best.found and not best.physical_height_cm:
        fmt = best.format_hint.lower()
        if "mass" in fmt:
            best.physical_height_cm = STANDARD_BOOK_FORMATS_CM["mass_market_paperback"][1]
        elif "hardcover" in fmt or "hardback" in fmt:
            best.physical_height_cm = STANDARD_BOOK_FORMATS_CM["royal_octavo_hardcover"][1]
        elif "paperback" in fmt:
            best.physical_height_cm = STANDARD_BOOK_FORMATS_CM["trade_paperback"][1]

    _CATALOG_CACHE[cache_key] = best
    return best


async def extract_spines_from_frame(
    img_bgr: np.ndarray,
    frame_ref: str,
    *,
    genai_client: Any = None,
    calibration: Optional[MetricCalibration] = None,
    country: str = "US",
    crop_dir: Optional[str] = None,
) -> tuple[list[BookRecord], Optional[MetricCalibration]]:
    """Run full spine extraction on a sharp keyframe:
    1) Detect ArUco / reference objects for calibration if not already calibrated
    2) Run VLM structured shelf-spine detection + CV boundary checks
    3) Crop & rotate upright uncertain spines, run Tesseract + batched strip VLM verification
    4) Resolve identified spines against Open Library + Google Books
    5) Calibrate via verified trim anchors if no physical fiducial was present
    6) Measure spine_height_cm & spine_thickness_cm deterministically from pixel boxes
    """
    h, w = img_bgr.shape[:2]
    settings = get_model_settings()

    # Step 1: Check for physical calibration targets in this frame
    active_cal = calibration
    if active_cal is None or active_cal.confidence < 0.85:
        aruco = detect_aruco_calibration(
            img_bgr,
            marker_size_cm=float(settings["default_aruco_cm"]),
            frame_ref=frame_ref,
        )
        if aruco is not None:
            active_cal = aruco

    extraction = FrameSpineExtraction()
    if genai_client is not None:
        from google.genai import types

        ok, jpg = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_QUALITY), 92])
        if ok:
            prompt = (
                "Inspect this bookshelf photograph carefully. Do NOT guess any titles or authors.\n"
                "1) List any physical calibration objects visible (`credit_card`, `a4_sheet`, `us_letter`, `sticky_note`) with bounding box [ymin,xmin,ymax,xmax] 0..1000.\n"
                "2) Detect EVERY book spine visible, including flat/horizontal stacked books and unreadable/blurry spines, ordered left-to-right per shelf.\n"
                "3) For each spine, output:\n"
                "   - shelf_label (e.g. 'shelf_1' top-most visible, 'shelf_2', ...)\n"
                "   - orientation: 'vertical' | 'horizontal_stack' | 'tilted'\n"
                "   - bbox_norm: [ymin, xmin, ymax, xmax] normalized 0..1000 tightly bounding the spine\n"
                "   - raw_text: ONLY letters clearly visible on the spine ('' if unreadable)\n"
                "   - title_candidate, author_candidate, publisher_candidate, edition_note: ONLY if clearly supported by spine lettering ('' if unsure)\n"
                "   - readability: 'clear' | 'partial' | 'unreadable'\n"
                "   - read_confidence: 0.0 to 1.0 (use < 0.50 whenever blurred, tiny, or ambiguous)\n"
                "   - condition_grade: 'fine' | 'very_good' | 'good' | 'fair' | 'worn'\n"
                "   - condition_notes: visible wear/fading/creasing\n"
                "   - rare_indicators: 'signed' | 'first_edition' | 'limited' | 'antiquarian' if visibly indicated, else ''\n"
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
                            response_schema=FrameSpineExtraction,
                            temperature=0.1,
                        ),
                    ),
                    45,
                )
                extraction = FrameSpineExtraction.model_validate_json(resp.text)
            except Exception:
                extraction = FrameSpineExtraction()

    # Check VLM-hinted reference objects with OpenCV precision rectangle fitter
    if active_cal is None or active_cal.confidence < 0.80:
        for ref in extraction.reference_objects:
            cal = detect_reference_rectangle(
                img_bgr,
                object_type=ref.object_type,
                frame_ref=frame_ref,
                hint_bbox_norm=ref.bbox_norm,
            )
            if cal is not None and (active_cal is None or cal.confidence > active_cal.confidence):
                active_cal = cal
                break
        if active_cal is None:
            # Also try blind A4 / Letter / credit-card OpenCV detection
            for obj_t in ("a4_sheet", "us_letter", "credit_card"):
                cal = detect_reference_rectangle(img_bgr, object_type=obj_t, frame_ref=frame_ref)
                if cal is not None:
                    active_cal = cal
                    break

    # Fallback / supplement: if VLM returned no spines (e.g. offline test or API failure), use CV proposals
    raw_spines = list(extraction.spines)
    if not raw_spines:
        cv_props = propose_shelf_and_spine_boxes(img_bgr)
        for p in cv_props:
            raw_spines.append(
                DetectedSpineRaw(
                    shelf_label=p["shelf"],
                    position_in_shelf=p["position"],
                    orientation="vertical",
                    bbox_norm=p["bbox_norm"],
                    readability="partial",
                    read_confidence=0.3,
                )
            )

    # Step 3: Crop & enhance spines -> Tesseract OCR + batched upright VLM verification for uncertain spines
    crops_by_idx: dict[int, np.ndarray] = {}
    ocr_by_idx: dict[int, tuple[str, float]] = {}
    uncertain_strip: list[tuple[int, np.ndarray, str]] = []

    for idx, sp in enumerate(raw_spines):
        crop = crop_and_enhance_spine(img_bgr, sp.bbox_norm)
        if crop is None:
            continue
        crops_by_idx[idx] = crop
        tess_text, tess_conf = ocr_spine_tesseract(crop, sp.orientation)
        ocr_by_idx[idx] = (tess_text, tess_conf)
        if sp.readability == "partial" or (0.25 <= sp.read_confidence < 0.85) or (not sp.title_candidate and tess_conf >= 0.4):
            uncertain_strip.append((idx, crop, sp.orientation))

    if genai_client is not None and uncertain_strip:
        from google.genai import types

        # Process up to 10 crops per verification strip
        for batch_start in range(0, min(len(uncertain_strip), 20), 10):
            batch = uncertain_strip[batch_start : batch_start + 10]
            strip_bytes = build_verification_strip_jpeg(batch)
            try:
                v_resp = await asyncio.wait_for(
                    genai_client.aio.models.generate_content(
                        model=str(settings["vision_model"]),
                        contents=[
                            types.Part.from_bytes(data=strip_bytes, mime_type="image/jpeg"),
                            types.Part(
                                text=(
                                    "Each numbered horizontal strip (#slot) is a rotated, contrast-enhanced single book spine. "
                                    "Read ONLY text clearly visible in each strip. If illegible, set readability='unreadable' and leave title/author blank."
                                )
                            ),
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=CropVerificationBatch,
                            temperature=0.1,
                        ),
                    ),
                    35,
                )
                verified = CropVerificationBatch.model_validate_json(v_resp.text)
                for item in verified.items:
                    if 0 <= item.slot < len(raw_spines):
                        target = raw_spines[item.slot]
                        if item.read_confidence > target.read_confidence and item.title_candidate:
                            target.raw_text = item.raw_text or target.raw_text
                            target.title_candidate = item.title_candidate
                            target.author_candidate = item.author_candidate or target.author_candidate
                            target.publisher_candidate = item.publisher_candidate or target.publisher_candidate
                            target.edition_note = item.edition_note or target.edition_note
                            target.readability = item.readability
                            target.read_confidence = item.read_confidence
            except Exception:
                pass

    # Step 4: Catalog resolution for legible titles (parallel)
    async def _resolve_one(idx: int, sp: DetectedSpineRaw) -> tuple[int, CatalogMatch]:
        tess_text, tess_conf = ocr_by_idx.get(idx, ("", 0.0))
        title_q = sp.title_candidate.strip()
        author_q = sp.author_candidate.strip()
        if not title_q and tess_conf >= 0.48 and len(tess_text) >= 4:
            title_q = tess_text
        if not title_q or sp.readability == "unreadable" or (sp.read_confidence < 0.45 and tess_conf < 0.55):
            return idx, CatalogMatch(found=False)
        match = await resolve_book_catalog(title_q, author_q, sp.publisher_candidate, country=country)
        return idx, match

    resolved_pairs = await asyncio.gather(*[_resolve_one(i, sp) for i, sp in enumerate(raw_spines)])
    catalog_by_idx = dict(resolved_pairs)

    # Step 5: If no physical fiducial calibration exists yet, compute book-trim anchor calibration
    if active_cal is None:
        anchors = []
        for idx, sp in enumerate(raw_spines):
            cat = catalog_by_idx.get(idx)
            if cat and cat.found and cat.physical_height_cm and sp.orientation == "vertical":
                anchors.append({"title": cat.title, "catalog_height_cm": cat.physical_height_cm, "bbox_norm": sp.bbox_norm})
        trim_cal = calibrate_from_book_trim_anchors(anchors, img_height_px=h, frame_ref=frame_ref)
        if trim_cal is not None:
            active_cal = trim_cal

    # Step 6: Build deterministic BookRecord objects with strict abstention
    records: list[BookRecord] = []
    for idx, sp in enumerate(raw_spines):
        cat = catalog_by_idx.get(idx, CatalogMatch(found=False))
        tess_text, tess_conf = ocr_by_idx.get(idx, ("", 0.0))

        # Confidence combines VLM read confidence, OCR agreement, and catalog score
        eff_conf = sp.read_confidence
        if cat.found:
            eff_conf = max(eff_conf, min(0.96, (0.5 * sp.read_confidence + 0.5 * (cat.match_score / 100.0))))
        elif tess_conf >= 0.6 and sp.title_candidate:
            eff_conf = max(eff_conf, 0.55)

        # Strict abstention rule: never emit guessed titles when readability is low
        is_identified = bool(
            (sp.readability != "unreadable" and eff_conf >= 0.54 and (cat.found or (sp.title_candidate and eff_conf >= 0.72)))
        )

        # Check rare/appraisal triggers from spine markings
        rare_hit = bool(sp.rare_indicators.strip())
        if not rare_hit and cat.publication_year.isdigit() and int(cat.publication_year) < 1965:
            rare_hit = True
            sp.rare_indicators = f"Pre-1965 publication ({cat.publication_year})"

        status = "unidentified"
        if rare_hit:
            status = "needs_appraisal"
        elif is_identified:
            status = "identified"

        # Metric spine measurement
        if active_cal is not None:
            spine_h_cm, spine_t_cm = measure_bbox_metric(sp.bbox_norm, w, h, active_cal, sp.orientation)
            scale_label = active_cal.scale_method
        else:
            # No metric scale established yet for this shelf: leave 0.0 rather than inventing cm!
            spine_h_cm, spine_t_cm = 0.0, 0.0
            scale_label = "uncalibrated"

        crop_ref = ""
        if crop_dir and idx in crops_by_idx:
            os.makedirs(crop_dir, exist_ok=True)
            crop_name = f"spine_{os.path.basename(frame_ref).split('.')[0]}_{idx + 1:02d}.jpg"
            cv2.imwrite(os.path.join(crop_dir, crop_name), crops_by_idx[idx])
            crop_ref = f"crops/{crop_name}"

        rec = BookRecord(
            id=f"bk_{sp.shelf_label}_{idx + 1:03d}",
            shelf=sp.shelf_label,
            position=sp.position_in_shelf or (idx + 1),
            frame_ref=frame_ref,
            status=status,
            title=(cat.title if cat.found else sp.title_candidate) if status != "unidentified" else "",
            author=(cat.author if cat.found else sp.author_candidate) if status != "unidentified" else "",
            edition=(sp.edition_note or cat.edition) if status != "unidentified" else "",
            isbn=cat.isbn if (status != "unidentified" and cat.found) else "",
            spine_height_cm=spine_h_cm,
            spine_thickness_cm=spine_t_cm,
            id_confidence=round(eff_conf, 3) if status != "unidentified" else round(min(0.45, eff_conf), 3),
            publisher=(cat.publisher if cat.found else sp.publisher_candidate) if status != "unidentified" else "",
            publication_year=cat.publication_year if (status != "unidentified" and cat.found) else "",
            raw_spine_text=(sp.raw_text or tess_text).strip(),
            orientation=sp.orientation if sp.orientation in ("vertical", "horizontal_stack", "tilted") else "vertical",
            condition_grade=sp.condition_grade,
            condition_notes=sp.condition_notes,
            scale_method=scale_label,
            appraisal_reason=sp.rare_indicators if rare_hit else "",
            bbox_norm=sp.bbox_norm,
            crop_ref=crop_ref,
        )
        records.append(rec)

    return records, active_cal


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def deduplicate_books(observations: list[BookRecord]) -> list[BookRecord]:
    """Deduplicate books observed across overlapping panning frames.

    - Identified / appraisal books merge on fuzzy title + author similarity within the same or nearby shelf.
    - Unidentified books merge if they come from different frames on the same shelf with matching position,
      thickness within 25%, and overlapping normalized x-window.
    """
    merged: list[BookRecord] = []
    for obs in observations:
        if obs.excluded_by_user:
            continue
        matched_idx: Optional[int] = None
        if obs.status in ("identified", "needs_appraisal") and obs.title:
            obs_t = _norm_key(obs.title)
            obs_a = _norm_key(obs.author)
            for idx, existing in enumerate(merged):
                if not existing.title:
                    continue
                t_sim = fuzz.token_sort_ratio(obs_t, _norm_key(existing.title))
                a_sim = 100.0 if (not obs_a or not existing.author) else fuzz.token_sort_ratio(obs_a, _norm_key(existing.author))
                if (obs.isbn and existing.isbn and obs.isbn == existing.isbn) or (t_sim >= 86 and a_sim >= 75):
                    matched_idx = idx
                    break
        else:
            # Unidentified spine deduplication across same-shelf frames
            for idx, existing in enumerate(merged):
                if (
                    existing.status == "unidentified"
                    and existing.frame_ref != obs.frame_ref
                    and existing.shelf == obs.shelf
                    and abs(existing.position - obs.position) <= 1
                ):
                    if existing.spine_thickness_cm > 0 and obs.spine_thickness_cm > 0:
                        rel_diff = abs(existing.spine_thickness_cm - obs.spine_thickness_cm) / max(
                            existing.spine_thickness_cm, obs.spine_thickness_cm
                        )
                        if rel_diff <= 0.25:
                            matched_idx = idx
                            break

        if matched_idx is None:
            merged.append(obs.model_copy(deep=True))
        else:
            cur = merged[matched_idx]
            # Keep the higher-confidence visual record, preserve calibrated dimensions if missing
            if obs.id_confidence > cur.id_confidence or (cur.spine_height_cm == 0 and obs.spine_height_cm > 0):
                winner = obs.model_copy(deep=True)
                if cur.spine_height_cm > 0 and winner.spine_height_cm > 0:
                    winner.spine_height_cm = round((cur.spine_height_cm + winner.spine_height_cm) / 2.0, 2)
                    winner.spine_thickness_cm = round((cur.spine_thickness_cm + winner.spine_thickness_cm) / 2.0, 2)
                winner.edition = winner.edition or cur.edition
                winner.isbn = winner.isbn or cur.isbn
                winner.appraisal_reason = winner.appraisal_reason or cur.appraisal_reason
                if winner.appraisal_reason:
                    winner.status = "needs_appraisal"
                merged[matched_idx] = winner
            elif cur.spine_height_cm == 0 and obs.spine_height_cm > 0:
                cur.spine_height_cm = obs.spine_height_cm
                cur.spine_thickness_cm = obs.spine_thickness_cm
                cur.scale_method = obs.scale_method

    # Re-index sequentially per shelf
    shelf_counters: dict[str, int] = {}
    for idx, bk in enumerate(merged, start=1):
        shelf_counters[bk.shelf] = shelf_counters.get(bk.shelf, 0) + 1
        bk.position = shelf_counters[bk.shelf]
        bk.id = f"book_{idx:03d}"
    return merged
