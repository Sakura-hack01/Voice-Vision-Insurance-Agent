"""Deterministic metric scale calibration from physical references & catalog anchors.

Never asks a language model to guess dimensions in centimetres. Every scale
factor is computed mathematically from:
1. ArUco fiducial marker (OpenCV sub-pixel corner homography)
2. Standard reference object (credit/ID card, A4 sheet, US Letter, sticky note)
3. User-stated shelf or bookcase width (plus OpenCV upright span detection)
4. Cross-checked ISBN / catalog physical trim dimensions of resolved books
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from app.config import KNOWN_BOOKCASES_CM, REFERENCE_OBJECTS_CM


@dataclass
class MetricCalibration:
    scale_method: str
    cm_per_px_x: float
    cm_per_px_y: float
    confidence: float
    frame_ref: str = ""
    reference_label: str = ""
    homography_px_to_cm: Optional[list[list[float]]] = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def avg_cm_per_px(self) -> float:
        return float((self.cm_per_px_x + self.cm_per_px_y) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale_method": self.scale_method,
            "cm_per_px_x": round(self.cm_per_px_x, 6),
            "cm_per_px_y": round(self.cm_per_px_y, 6),
            "confidence": round(self.confidence, 3),
            "frame_ref": self.frame_ref,
            "reference_label": self.reference_label,
            "details": self.details,
        }


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_aruco_calibration(
    img_bgr: np.ndarray,
    marker_size_cm: float = 10.0,
    frame_ref: str = "",
) -> Optional[MetricCalibration]:
    """Detect ArUco DICT_4X4_50 markers and compute exact pixel-to-cm homography."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(corners) == 0:
        return None

    # Use the largest detected marker for maximal pixel precision
    best_idx = 0
    best_area = -1.0
    for idx, c in enumerate(corners):
        pts = c[0].astype(np.float32)
        area = float(cv2.contourArea(pts))
        if area > best_area:
            best_area = area
            best_idx = idx

    if best_area < 180.0:
        return None

    img_pts = _order_quad_points(corners[best_idx][0].astype(np.float32))
    w_top = float(np.linalg.norm(img_pts[1] - img_pts[0]))
    w_bot = float(np.linalg.norm(img_pts[2] - img_pts[3]))
    h_left = float(np.linalg.norm(img_pts[3] - img_pts[0]))
    h_right = float(np.linalg.norm(img_pts[2] - img_pts[1]))
    avg_w_px = (w_top + w_bot) / 2.0
    avg_h_px = (h_left + h_right) / 2.0
    if avg_w_px <= 5.0 or avg_h_px <= 5.0:
        return None

    world_pts = np.array(
        [
            [0.0, 0.0],
            [marker_size_cm, 0.0],
            [marker_size_cm, marker_size_cm],
            [0.0, marker_size_cm],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(img_pts, world_pts)
    marker_id = int(np.asarray(ids).ravel()[best_idx])
    return MetricCalibration(
        scale_method=f"aruco_marker:DICT_4X4_50_id{marker_id}_{marker_size_cm:g}cm",
        cm_per_px_x=marker_size_cm / avg_w_px,
        cm_per_px_y=marker_size_cm / avg_h_px,
        confidence=0.96,
        frame_ref=frame_ref,
        reference_label=f"ArUco ID {marker_id} ({marker_size_cm:g}x{marker_size_cm:g} cm)",
        homography_px_to_cm=H.tolist() if H is not None else None,
        details={
            "marker_id": marker_id,
            "marker_size_cm": marker_size_cm,
            "avg_w_px": round(avg_w_px, 2),
            "avg_h_px": round(avg_h_px, 2),
        },
    )


def detect_reference_rectangle(
    img_bgr: np.ndarray,
    object_type: str = "a4_sheet",
    frame_ref: str = "",
    hint_bbox_norm: Optional[list[int]] = None,
) -> Optional[MetricCalibration]:
    """Detect a known planar rectangular reference object (A4, US Letter, credit card, sticky note).

    If hint_bbox_norm [ymin, xmin, ymax, xmax] (0..1000) is supplied, searches inside that ROI
    for the crispest rectangular contour; otherwise scans high-contrast quads matching the aspect ratio.
    """
    if object_type not in REFERENCE_OBJECTS_CM:
        return None
    ref_w_cm, ref_h_cm = REFERENCE_OBJECTS_CM[object_type]
    expected_ratio = max(ref_w_cm, ref_h_cm) / min(ref_w_cm, ref_h_cm)

    img_h, img_w = img_bgr.shape[:2]
    x_off, y_off = 0, 0
    roi = img_bgr
    if hint_bbox_norm and len(hint_bbox_norm) == 4:
        ymin, xmin, ymax, xmax = hint_bbox_norm
        pad_x = int(0.04 * img_w)
        pad_y = int(0.04 * img_h)
        x0 = max(0, int(xmin / 1000.0 * img_w) - pad_x)
        y0 = max(0, int(ymin / 1000.0 * img_h) - pad_y)
        x1 = min(img_w, int(xmax / 1000.0 * img_w) + pad_x)
        y1 = min(img_h, int(ymax / 1000.0 * img_h) + pad_y)
        if x1 - x0 > 20 and y1 - y0 > 20:
            roi = img_bgr[y0:y1, x0:x1]
            x_off, y_off = x0, y0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 160)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_quad = None
    best_score = -1.0
    roi_area = float(roi.shape[0] * roi.shape[1])

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
        area = float(cv2.contourArea(cnt))
        if area < max(400.0, 0.002 * roi_area):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
        w_px = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2.0
        h_px = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2.0
        if min(w_px, h_px) < 15.0:
            continue
        ratio = max(w_px, h_px) / min(w_px, h_px)
        ratio_err = abs(ratio - expected_ratio) / expected_ratio
        if ratio_err > 0.18:
            continue
        score = (1.0 - ratio_err) * np.sqrt(area)
        if score > best_score:
            best_score = score
            best_quad = (quad, w_px, h_px, ratio_err)

    if best_quad is None:
        if hint_bbox_norm and len(hint_bbox_norm) == 4:
            # Fallback to hinted bounding box when contour edges are broken by glare
            ymin, xmin, ymax, xmax = hint_bbox_norm
            w_px = max(10.0, (xmax - xmin) / 1000.0 * img_w)
            h_px = max(10.0, (ymax - ymin) / 1000.0 * img_h)
            landscape = w_px >= h_px
            real_w = max(ref_w_cm, ref_h_cm) if landscape else min(ref_w_cm, ref_h_cm)
            real_h = min(ref_w_cm, ref_h_cm) if landscape else max(ref_w_cm, ref_h_cm)
            return MetricCalibration(
                scale_method=f"reference_object:{object_type}_bbox",
                cm_per_px_x=real_w / w_px,
                cm_per_px_y=real_h / h_px,
                confidence=0.80,
                frame_ref=frame_ref,
                reference_label=f"{object_type.replace('_', ' ')} ({real_w:g}x{real_h:g} cm)",
                details={"w_px": round(w_px, 1), "h_px": round(h_px, 1)},
            )
        return None

    quad, w_px, h_px, ratio_err = best_quad
    quad_full = quad + np.array([[x_off, y_off]], dtype=np.float32)
    landscape = w_px >= h_px
    real_w = max(ref_w_cm, ref_h_cm) if landscape else min(ref_w_cm, ref_h_cm)
    real_h = min(ref_w_cm, ref_h_cm) if landscape else max(ref_w_cm, ref_h_cm)
    world_pts = np.array([[0.0, 0.0], [real_w, 0.0], [real_w, real_h], [0.0, real_h]], dtype=np.float32)
    H, _ = cv2.findHomography(quad_full, world_pts)
    conf = max(0.75, min(0.94, 0.94 - ratio_err))
    return MetricCalibration(
        scale_method=f"reference_object:{object_type}",
        cm_per_px_x=float(real_w / w_px),
        cm_per_px_y=float(real_h / h_px),
        confidence=float(conf),
        frame_ref=frame_ref,
        reference_label=f"{object_type.replace('_', ' ')} ({real_w:g}x{real_h:g} cm)",
        homography_px_to_cm=H.tolist() if H is not None else None,
        details={"w_px": round(float(w_px), 1), "h_px": round(float(h_px), 1), "ratio_err": round(float(ratio_err), 3)},
    )


def detect_bookcase_span_px(img_bgr: np.ndarray) -> Optional[tuple[int, int]]:
    """Estimate primary horizontal bookcase span [x_left, x_right] via vertical structural edge energy."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    col_energy = np.mean(sobel_x[int(h * 0.1) : int(h * 0.9), :], axis=0)
    # Smooth energy slightly and look for strong left/right outer uprights
    kernel = np.ones(max(3, w // 120)) / max(3, w // 120)
    smooth = np.convolve(col_energy, kernel, mode="same")
    thresh = np.percentile(smooth, 82)
    left_region = smooth[: int(w * 0.45)]
    right_region = smooth[int(w * 0.55) :]
    if len(left_region) == 0 or len(right_region) == 0:
        return None
    lx = int(np.argmax(left_region))
    rx = int(w * 0.55) + int(np.argmax(right_region))
    if smooth[lx] < thresh * 0.6 or smooth[rx] < thresh * 0.6 or (rx - lx) < w * 0.25:
        return None
    return lx, rx


def calibrate_from_stated_shelf(
    img_bgr: np.ndarray,
    shelf_width_cm: float,
    shelf_bbox_norm: Optional[list[int]] = None,
    frame_ref: str = "",
    label: str = "user-stated shelf width",
) -> Optional[MetricCalibration]:
    """Calibrate pixel scale from a known or user-stated shelf/bookcase width in cm."""
    if shelf_width_cm <= 10.0:
        return None
    img_h, img_w = img_bgr.shape[:2]
    if shelf_bbox_norm and len(shelf_bbox_norm) == 4:
        span_px = max(20.0, (shelf_bbox_norm[3] - shelf_bbox_norm[1]) / 1000.0 * img_w)
        conf = 0.86
    else:
        span = detect_bookcase_span_px(img_bgr)
        if span is not None:
            span_px = float(span[1] - span[0])
            conf = 0.78
        else:
            # Conservative fallback: full frame width spans shelf only when explicitly framed
            span_px = float(img_w * 0.88)
            conf = 0.65

    cm_per_px = float(shelf_width_cm) / span_px
    method = f"known_furniture:{label}" if label in KNOWN_BOOKCASES_CM else "user_stated_shelf_width"
    return MetricCalibration(
        scale_method=method,
        cm_per_px_x=cm_per_px,
        cm_per_px_y=cm_per_px,
        confidence=conf,
        frame_ref=frame_ref,
        reference_label=f"{label} ({shelf_width_cm:g} cm)",
        details={"shelf_width_cm": shelf_width_cm, "span_px": round(span_px, 1)},
    )


def calibrate_from_book_trim_anchors(
    anchors: list[dict[str, Any]],
    img_height_px: int,
    frame_ref: str = "",
) -> Optional[MetricCalibration]:
    """Derive scale from resolved ISBN books with verified physical height in cm.

    Each anchor dict must contain `catalog_height_cm` (> 8 cm) and `bbox_norm` ([ymin, xmin, ymax, xmax]).
    Rejects outliers via MAD and returns median scale.
    """
    scales: list[float] = []
    used_titles: list[str] = []
    for item in anchors:
        h_cm = float(item.get("catalog_height_cm") or 0.0)
        bbox = item.get("bbox_norm") or []
        if h_cm < 10.0 or h_cm > 45.0 or len(bbox) != 4:
            continue
        h_px = (float(bbox[2]) - float(bbox[0])) / 1000.0 * float(img_height_px)
        if h_px < 18.0:
            continue
        scales.append(h_cm / h_px)
        if item.get("title"):
            used_titles.append(str(item["title"]))

    if not scales:
        return None
    arr = np.array(scales, dtype=np.float64)
    med = float(np.median(arr))
    if len(arr) >= 3:
        mad = float(np.median(np.abs(arr - med)))
        if mad > 1e-6:
            inliers = arr[np.abs(arr - med) <= 2.5 * mad]
            if len(inliers) > 0:
                med = float(np.median(inliers))
    spread = float(np.std(arr) / med) if med > 0 and len(arr) > 1 else 0.12
    conf = max(0.55, min(0.84, (0.72 + 0.04 * min(4, len(arr))) - spread))
    return MetricCalibration(
        scale_method=f"book_trim_anchor:{len(scales)}_editions",
        cm_per_px_x=med,
        cm_per_px_y=med,
        confidence=round(conf, 3),
        frame_ref=frame_ref,
        reference_label=f"{len(scales)} catalog-verified book trim anchor(s)",
        details={"anchor_count": len(scales), "sample_titles": used_titles[:4], "spread": round(spread, 3)},
    )


def measure_bbox_metric(
    bbox_norm: list[int],
    img_w: int,
    img_h: int,
    calibration: MetricCalibration,
    orientation: str = "vertical",
) -> tuple[float, float]:
    """Return (spine_height_cm, spine_thickness_cm) for a book bounding box.

    For vertical upright books, height is the vertical span and thickness is horizontal.
    For horizontal stacked books, the book lies on its side so spine_height_cm is the
    horizontal width and spine_thickness_cm is the vertical thickness.
    """
    if len(bbox_norm) != 4 or img_w <= 0 or img_h <= 0:
        return 0.0, 0.0
    ymin, xmin, ymax, xmax = bbox_norm
    x0 = xmin / 1000.0 * img_w
    x1 = xmax / 1000.0 * img_w
    y0 = ymin / 1000.0 * img_h
    y1 = ymax / 1000.0 * img_h

    if calibration.homography_px_to_cm is not None:
        H = np.array(calibration.homography_px_to_cm, dtype=np.float64)
        pts = np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.float64)
        warped = cv2.perspectiveTransform(pts, H).reshape(4, 2)
        w_cm = float((np.linalg.norm(warped[1] - warped[0]) + np.linalg.norm(warped[2] - warped[3])) / 2.0)
        h_cm = float((np.linalg.norm(warped[3] - warped[0]) + np.linalg.norm(warped[2] - warped[1])) / 2.0)
    else:
        w_cm = abs(x1 - x0) * calibration.cm_per_px_x
        h_cm = abs(y1 - y0) * calibration.cm_per_px_y

    if orientation == "horizontal_stack":
        # Lying flat: the longer dimension along the shelf is spine height, thinner vertical dimension is thickness
        spine_h = max(w_cm, h_cm)
        spine_t = min(w_cm, h_cm)
    else:
        spine_h = h_cm
        spine_t = w_cm
    return round(max(0.0, spine_h), 2), round(max(0.0, spine_t), 2)


def build_aruco_svg(marker_id: int = 0, size_cm: float = 10.0) -> str:
    """Return a printable ArUco DICT_4X4_50 SVG calibration target."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    grid = cv2.aruco.generateImageMarker(dictionary, max(0, min(49, marker_id)), 6)
    cell_rects = [
        f'<rect x="{c}" y="{r}" width="1" height="1" fill="#0B0B0C" />'
        for r in range(6)
        for c in range(6)
        if grid[r, c] == 0
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_cm}cm" height="{size_cm + 1.2}cm" viewBox="-0.5 -0.5 7 8.2">'
        f'<rect x="-0.5" y="-0.5" width="7" height="8.2" fill="#FFFFFF" stroke="#0B0B0C" stroke-width="0.06" />'
        f'<g>{"".join(cell_rects)}</g>'
        f'<text x="3" y="6.9" text-anchor="middle" font-family="monospace" font-size="0.42" fill="#0B0B0C">'
        f'RISD CALIBRATION TARGET · ARUCO ID {marker_id} · {size_cm:g}x{size_cm:g} CM</text>'
        f'</svg>'
    )
