"""Single-sweep room surface area geometry & RISD SVG floorplan generator.

Measures room length, width, ceiling height, floor area, total wall area,
and shelved wall area directly from the single continuous camera sweep:
- Groups keyframes into wall segments using DeviceOrientation yaw deltas or visual pan flow.
- Computes ceiling height via vertical cross-ratio / calibrated wall scale.
- Computes wall lengths via calibrated reference span or panoramic angular sweep + camera distance Z.
- Handles both rectangular and non-rectangular (L-shaped / polygonal) rooms via closed-loop
  2D vertex reconstruction and the Shoelace polygon area formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.calibration import MetricCalibration
from app.config import get_model_settings
from app.schemas import NonBookItem, RoomGeometry


@dataclass
class SweepWallObservation:
    frame_ref: str
    timestamp_s: float
    img_w: int
    img_h: int
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    pan_dx_px: float = 0.0
    calibration: Optional[MetricCalibration] = None
    wall_id_hint: str = ""
    ceiling_y_norm: Optional[int] = None  # 0..1000
    floor_y_norm: Optional[int] = None    # 0..1000
    wall_left_x_norm: Optional[int] = None
    wall_right_x_norm: Optional[int] = None
    ref_bbox_norm: Optional[list[int]] = None
    ref_width_cm: float = 0.0
    ref_height_cm: float = 0.0
    shelved_boxes_cm: list[tuple[float, float]] = field(default_factory=list)


class WallBoundsVision(BaseModel):
    wall_id: str = "wall_1"
    ceiling_y_norm: Optional[int] = None
    floor_y_norm: Optional[int] = None
    left_corner_x_norm: Optional[int] = None
    right_corner_x_norm: Optional[int] = None
    is_corner_turn: bool = False
    confidence: float = 0.0


def detect_ceiling_floor_lines_cv(img_bgr: np.ndarray) -> tuple[Optional[int], Optional[int]]:
    """Estimate normalized [ceiling_y, floor_y] (0..1000) via horizontal Hough lines in upper/lower bands."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(40, w // 6), minLineLength=w // 4, maxLineGap=w // 12)
    if lines is None:
        return None, None

    top_ys: list[int] = []
    bot_ys: list[int] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if abs(y2 - y1) > max(6, int(0.02 * h)):
            continue
        ym = (y1 + y2) // 2
        if ym < int(0.28 * h):
            top_ys.append(ym)
        elif ym > int(0.72 * h):
            bot_ys.append(ym)

    ceil_norm = int(round(min(top_ys) * 1000 / h)) if top_ys else None
    floor_norm = int(round(max(bot_ys) * 1000 / h)) if bot_ys else None
    return ceil_norm, floor_norm


def _unwrap_yaw_deltas(yaws: list[float]) -> list[float]:
    if not yaws:
        return []
    deltas = [0.0]
    for i in range(1, len(yaws)):
        d = (yaws[i] - yaws[i - 1] + 180.0) % 360.0 - 180.0
        deltas.append(d)
    return deltas


def group_observations_into_walls(
    observations: list[SweepWallObservation],
    hfov_deg: float = 66.0,
) -> list[list[SweepWallObservation]]:
    """Partition sequential sweep frames into distinct wall segments."""
    if not observations:
        return []

    # Check if explicit wall_id_hints exist across multiple distinct labels
    explicit_ids = [o.wall_id_hint for o in observations if o.wall_id_hint]
    if len(set(explicit_ids)) >= 2 and len(explicit_ids) >= len(observations) * 0.6:
        groups: dict[str, list[SweepWallObservation]] = {}
        for o in observations:
            key = o.wall_id_hint or "wall_1"
            groups.setdefault(key, []).append(o)
        return list(groups.values())

    # Otherwise group by cumulative yaw angle turns (~75 degrees triggers next wall)
    has_imu = sum(o.yaw_deg is not None for o in observations) >= max(2, len(observations) // 2)
    walls: list[list[SweepWallObservation]] = [[observations[0]]]
    cum_turn = 0.0

    for idx in range(1, len(observations)):
        prev = observations[idx - 1]
        curr = observations[idx]
        if has_imu and prev.yaw_deg is not None and curr.yaw_deg is not None:
            d = abs(((curr.yaw_deg - prev.yaw_deg) + 180.0) % 360.0 - 180.0)
        else:
            f_px = (curr.img_w / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
            d = math.degrees(abs(curr.pan_dx_px) / max(1.0, f_px))
        cum_turn += d
        if cum_turn >= 72.0:
            walls.append([curr])
            cum_turn = 0.0
        else:
            walls[-1].append(curr)
    return walls


def _shoelace_area(vertices: list[tuple[float, float]]) -> float:
    if len(vertices) < 3:
        return 0.0
    total = 0.0
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def render_svg_floorplan(
    vertices_m: list[list[float]],
    shelving_items: list[NonBookItem],
    art_items: list[NonBookItem],
    length_m: float,
    width_m: float,
    height_m: float,
) -> str:
    """Render a crisp RISD Swiss-grid architectural SVG floorplan from measured room geometry."""
    pad = 46
    svg_w, svg_h = 460, 320
    if not vertices_m:
        vertices_m = [[0.0, 0.0], [length_m, 0.0], [length_m, width_m], [0.0, width_m]]

    xs = [p[0] for p in vertices_m]
    ys = [p[1] for p in vertices_m]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(0.5, max_x - min_x)
    span_y = max(0.5, max_y - min_y)
    scale = min((svg_w - 2 * pad) / span_x, (svg_h - 2 * pad) / span_y)

    def px(pt: list[float]) -> tuple[float, float]:
        return (
            round(pad + (pt[0] - min_x) * scale, 1),
            round(pad + (max_y - pt[1]) * scale, 1),
        )

    poly_pts = " ".join(f"{px(p)[0]},{px(p)[1]}" for p in vertices_m)

    # Place shelving units along perimeter walls proportionally for schematic visualization
    shelf_rects = ""
    cur_x = pad + 12
    for idx, sh in enumerate(shelving_items[:8]):
        w_m = max(0.4, (sh.dimensions_cm.w or 80.0) / 100.0)
        d_m = max(0.2, (sh.dimensions_cm.d or 28.0) / 100.0)
        rw = round(min(w_m * scale, (span_x * scale) * 0.45), 1)
        rh = round(max(8.0, d_m * scale), 1)
        ry = pad + 2 if idx < 4 else (svg_h - pad - rh - 2)
        if cur_x + rw > svg_w - pad:
            cur_x = pad + 12
        shelf_rects += (
            f'<rect x="{cur_x}" y="{ry}" width="{rw}" height="{rh}" '
            f'fill="#2454FF" fill-opacity="0.18" stroke="#2454FF" stroke-width="1.5" />'
            f'<text x="{cur_x + 3}" y="{ry + rh - 3}" font-family="JetBrains Mono, monospace" font-size="8" fill="#2454FF">S{idx + 1}</text>'
        )
        cur_x += rw + 10

    art_dots = ""
    for idx, art in enumerate(art_items[:6]):
        ax = round(pad + 18 + idx * 24, 1)
        ay = round(svg_h - pad - 14, 1)
        color = "#D93025" if art.status == "needs_appraisal" else "#137333"
        art_dots += f'<circle cx="{ax}" cy="{ay}" r="4" fill="{color}" />'

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="Measured Room Floorplan">'
        f'<rect width="{svg_w}" height="{svg_h}" fill="#F7F6F2" stroke="#D8D6CF" stroke-width="1" />'
        f'<defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">'
        f'<path d="M 20 0 L 0 0 0 20" fill="none" stroke="#E7E5DD" stroke-width="0.7"/></pattern></defs>'
        f'<rect x="12" y="12" width="{svg_w - 24}" height="{svg_h - 24}" fill="url(#grid)" />'
        f'<polygon points="{poly_pts}" fill="#FFFFFF" stroke="#0B0B0C" stroke-width="2.5" />'
        f'{shelf_rects}{art_dots}'
        f'<text x="{svg_w / 2}" y="26" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11" fill="#0B0B0C">'
        f'PLAN · {length_m:.2f}m × {width_m:.2f}m · CEIL {height_m:.2f}m</text>'
        f'<text x="20" y="{svg_h - 14}" font-family="JetBrains Mono, monospace" font-size="9" fill="#52525B">'
        f'BLUE: SHELVING FOOTPRINT · RED: ART/APPRAISAL</text>'
        f'</svg>'
    )


def compute_room_geometry(
    observations: list[SweepWallObservation],
    items: list[NonBookItem],
    *,
    fallback_calibration: Optional[MetricCalibration] = None,
    hfov_deg: Optional[float] = None,
) -> RoomGeometry:
    """Compute room dimensions, floor area, total wall area, and shelved wall area from a single sweep."""
    settings = get_model_settings()
    fov = float(hfov_deg or settings["default_hfov_deg"])

    shelving_items = [it for it in items if it.category == "shelving" and not it.excluded_by_user]
    art_items = [it for it in items if it.is_artwork_or_portrait and not it.excluded_by_user]
    shelved_wall_area = round(
        sum(
            max(0.0, (it.dimensions_cm.w / 100.0) * (it.dimensions_cm.h / 100.0))
            for it in shelving_items
        ),
        2,
    )

    if not observations:
        return RoomGeometry(
            shelved_wall_area_m2=shelved_wall_area,
            shelved_wall_area_sqft=round(shelved_wall_area * 10.7639, 2),
            scale_method=fallback_calibration.scale_method if fallback_calibration else "none",
            shape_type="unknown",
            shape_handling="No wall observations captured yet.",
        )

    wall_groups = group_observations_into_walls(observations, hfov_deg=fov)
    heights_m: list[float] = []
    wall_lengths_m: list[float] = []
    wall_segments_meta: list[dict[str, Any]] = []
    scale_methods: list[str] = []

    for w_idx, group in enumerate(wall_groups, start=1):
        # Pick best-calibrated frame in wall segment
        cals = [o.calibration for o in group if o.calibration is not None]
        wall_cal = max(cals, key=lambda c: c.confidence) if cals else fallback_calibration
        if wall_cal:
            scale_methods.append(wall_cal.scale_method)

        # 1. Ceiling height via vertical cross-ratio or calibrated frame span
        wall_heights: list[float] = []
        for obs in group:
            c = obs.calibration or wall_cal
            if c is None:
                continue
            if obs.ceiling_y_norm is not None and obs.floor_y_norm is not None and obs.floor_y_norm > obs.ceiling_y_norm:
                span_norm = obs.floor_y_norm - obs.ceiling_y_norm
                # If a calibrated reference bbox + real height is in the same frame, use projective cross-ratio!
                if obs.ref_bbox_norm and len(obs.ref_bbox_norm) == 4 and obs.ref_height_cm > 10.0:
                    ref_span_norm = max(1, obs.ref_bbox_norm[2] - obs.ref_bbox_norm[0])
                    h_m = (obs.ref_height_cm / 100.0) * (span_norm / ref_span_norm)
                else:
                    h_px = span_norm / 1000.0 * obs.img_h
                    h_m = (h_px * c.cm_per_px_y) / 100.0
                if 1.9 <= h_m <= 6.5:
                    wall_heights.append(h_m)

        if wall_heights:
            heights_m.append(float(np.median(wall_heights)))

        # 2. Wall length via either corner-to-corner reference ratio OR panoramic sweep + depth Z
        wall_len_est: Optional[float] = None
        len_method = "uncalibrated"
        for obs in group:
            c = obs.calibration or wall_cal
            if c is None:
                continue
            if (
                obs.wall_left_x_norm is not None
                and obs.wall_right_x_norm is not None
                and obs.wall_right_x_norm > obs.wall_left_x_norm
            ):
                wall_span_norm = obs.wall_right_x_norm - obs.wall_left_x_norm
                if obs.ref_bbox_norm and len(obs.ref_bbox_norm) == 4 and obs.ref_width_cm > 10.0:
                    ref_span_norm = max(1, obs.ref_bbox_norm[3] - obs.ref_bbox_norm[1])
                    candidate = (obs.ref_width_cm / 100.0) * (wall_span_norm / ref_span_norm)
                else:
                    span_px = wall_span_norm / 1000.0 * obs.img_w
                    candidate = (span_px * c.cm_per_px_x) / 100.0
                if 0.8 <= candidate <= 20.0:
                    wall_len_est = candidate
                    len_method = "corner_span_ratio"
                    break

        if wall_len_est is None and wall_cal is not None:
            # Estimate camera-to-wall distance Z using focal length and calibrated cm/px
            rep = group[len(group) // 2]
            f_px = (rep.img_w / 2.0) / math.tan(math.radians(fov / 2.0))
            Z_m = (f_px * wall_cal.avg_cm_per_px) / 100.0
            # Total angular sweep across this wall segment
            yaws = [o.yaw_deg for o in group if o.yaw_deg is not None]
            if len(yaws) >= 2:
                deltas = _unwrap_yaw_deltas(yaws)
                sweep_deg = abs(sum(deltas)) + fov * 0.65
            else:
                pan_sum_px = sum(abs(o.pan_dx_px) for o in group)
                sweep_deg = math.degrees(pan_sum_px / max(1.0, f_px)) + fov * 0.78
            sweep_deg = max(22.0, min(128.0, sweep_deg))
            candidate = 2.0 * Z_m * math.tan(math.radians(sweep_deg / 2.0))
            if 0.8 <= candidate <= 20.0:
                wall_len_est = candidate
                len_method = f"angular_sweep_Z({Z_m:.2f}m,{sweep_deg:.0f}deg)"

        if wall_len_est is not None:
            wall_lengths_m.append(wall_len_est)
            wall_segments_meta.append(
                {
                    "wall_id": f"wall_{w_idx}",
                    "length_m": round(wall_len_est, 2),
                    "method": len_method,
                    "frames": len(group),
                }
            )

    height_m = round(float(np.median(heights_m)), 2) if heights_m else 2.6
    height_inferred = len(heights_m) == 0

    # Reconstruct 2D floor shape (rectangular vs L-shape / polygon)
    shape_type: str = "rectangle"
    shape_handling = ""
    vertices: list[list[float]] = []
    length_m = 0.0
    width_m = 0.0
    floor_area_m2 = 0.0
    perimeter_m = 0.0

    if len(wall_lengths_m) == 4:
        # Check opposing wall symmetry (within 22% -> rectangular approximation)
        opp_a = abs(wall_lengths_m[0] - wall_lengths_m[2]) / max(wall_lengths_m[0], wall_lengths_m[2])
        opp_b = abs(wall_lengths_m[1] - wall_lengths_m[3]) / max(wall_lengths_m[1], wall_lengths_m[3])
        if opp_a <= 0.22 and opp_b <= 0.22:
            d1 = (wall_lengths_m[0] + wall_lengths_m[2]) / 2.0
            d2 = (wall_lengths_m[1] + wall_lengths_m[3]) / 2.0
            length_m = round(max(d1, d2), 2)
            width_m = round(min(d1, d2), 2)
            floor_area_m2 = round(length_m * width_m, 2)
            perimeter_m = round(2.0 * (length_m + width_m), 2)
            vertices = [[0.0, 0.0], [length_m, 0.0], [length_m, width_m], [0.0, width_m]]
            shape_type = "rectangle"
            shape_handling = "4-wall orthogonal sweep; opposing wall pairs averaged into rectangular floor."
        else:
            # Trapezoidal / skewed quadrilateral via 90-degree closed polygon adjustment
            shape_type = "polygon"
            raw_pts = [(0.0, 0.0)]
            angles = [0.0, 90.0, 180.0, 270.0]
            for l_val, ang in zip(wall_lengths_m, angles):
                px, py = raw_pts[-1]
                raw_pts.append((px + l_val * math.cos(math.radians(ang)), py + l_val * math.sin(math.radians(ang))))
            # Distribute closure residual linearly across corners
            err_x, err_y = raw_pts[-1]
            closed = []
            for idx in range(4):
                frac = idx / 4.0
                closed.append([round(raw_pts[idx][0] - frac * err_x, 3), round(raw_pts[idx][1] - frac * err_y, 3)])
            vertices = closed
            floor_area_m2 = round(_shoelace_area([(v[0], v[1]) for v in closed]), 2)
            perimeter_m = round(sum(wall_lengths_m), 2)
            xs = [v[0] for v in closed]
            ys = [v[1] for v in closed]
            length_m = round(max(xs) - min(xs), 2)
            width_m = round(max(ys) - min(ys), 2)
            shape_handling = "Asymmetric 4-wall polygon; loop closure residual distributed and area computed via Shoelace formula."
    elif len(wall_lengths_m) >= 5:
        # Multi-wall / L-shaped / polygonal room (assume alternating 90-deg turns or recorded headings)
        shape_type = "L_shape" if len(wall_lengths_m) == 6 else "polygon"
        n = len(wall_lengths_m)
        # Reconstruct orthogonal L-shape turns when n == 6: [0, 90, 180, 270, 180, 270]
        if n == 6:
            angles = [0.0, 90.0, 180.0, 90.0, 180.0, 270.0]
        else:
            step = 360.0 / n
            angles = [i * step for i in range(n)]
        raw_pts = [(0.0, 0.0)]
        for l_val, ang in zip(wall_lengths_m, angles):
            px, py = raw_pts[-1]
            raw_pts.append((px + l_val * math.cos(math.radians(ang)), py + l_val * math.sin(math.radians(ang))))
        err_x, err_y = raw_pts[-1]
        closed = [
            [round(raw_pts[i][0] - (i / n) * err_x, 3), round(raw_pts[i][1] - (i / n) * err_y, 3)]
            for i in range(n)
        ]
        vertices = closed
        floor_area_m2 = round(_shoelace_area([(v[0], v[1]) for v in closed]), 2)
        perimeter_m = round(sum(wall_lengths_m), 2)
        xs = [v[0] for v in closed]
        ys = [v[1] for v in closed]
        length_m = round(max(xs) - min(xs), 2)
        width_m = round(max(ys) - min(ys), 2)
        shape_handling = (
            f"Non-rectangular {n}-wall {shape_type} decomposed via vertex reconstruction with loop-closure "
            "distribution and Shoelace area integration."
        )
    elif len(wall_lengths_m) in (1, 2, 3):
        # Partial sweep: construct rectangular estimate from observed orthogonal walls
        sorted_w = sorted(wall_lengths_m, reverse=True)
        length_m = round(sorted_w[0], 2)
        width_m = round(sorted_w[1] if len(sorted_w) >= 2 else sorted_w[0] * 0.8, 2)
        floor_area_m2 = round(length_m * width_m, 2)
        perimeter_m = round(2.0 * (length_m + width_m), 2)
        vertices = [[0.0, 0.0], [length_m, 0.0], [length_m, width_m], [0.0, width_m]]
        shape_type = "rectangle"
        shape_handling = (
            f"Partial wall sweep ({len(wall_lengths_m)}/4 walls directly measured); rectangular envelope extrapolated "
            "from observed calibrated walls."
        )
    else:
        shape_type = "unknown"
        shape_handling = "Insufficient calibrated wall views to measure room geometry."

    wall_area_m2 = round(perimeter_m * height_m, 2)
    scale_method_str = scale_methods[0] if scale_methods else (fallback_calibration.scale_method if fallback_calibration else "uncalibrated")

    # Confidence reflects wall coverage, scale confidence, and whether ceiling height was directly measured
    base_conf = fallback_calibration.confidence if fallback_calibration else 0.35
    coverage_factor = min(1.0, len(wall_lengths_m) / 4.0)
    height_penalty = 0.15 if height_inferred else 0.0
    conf = round(max(0.1, min(0.95, base_conf * (0.55 + 0.45 * coverage_factor) - height_penalty)), 3)

    svg = render_svg_floorplan(vertices, shelving_items, art_items, length_m, width_m, height_m)

    return RoomGeometry(
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        floor_area_m2=floor_area_m2,
        wall_area_m2=wall_area_m2,
        shelved_wall_area_m2=shelved_wall_area,
        scale_method=scale_method_str,
        confidence=conf,
        floor_area_sqft=round(floor_area_m2 * 10.7639, 2),
        wall_area_sqft=round(wall_area_m2 * 10.7639, 2),
        shelved_wall_area_sqft=round(shelved_wall_area * 10.7639, 2),
        shape_type=shape_type,  # type: ignore[arg-type]
        shape_handling=shape_handling,
        perimeter_m=perimeter_m,
        polygon_vertices_m=vertices,
        wall_segments=wall_segments_meta,
        svg_floorplan=svg,
    )
