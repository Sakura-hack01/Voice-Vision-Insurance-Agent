"""Real-time computer vision capture-quality & pan-stability analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from app.schemas import FrameQualityReport


@dataclass
class FrameTrackerState:
    prev_small_gray: Optional[np.ndarray] = None
    prev_timestamp_s: float = 0.0
    last_saved_small_gray: Optional[np.ndarray] = None
    last_saved_timestamp_s: float = -10.0


def decode_jpeg_bytes(jpeg_bytes: bytes) -> Optional[np.ndarray]:
    if not jpeg_bytes:
        return None
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _resize_to_width(gray: np.ndarray, target_width: int = 640) -> np.ndarray:
    h, w = gray.shape[:2]
    if w == 0 or h == 0:
        return gray
    if w == target_width:
        return gray
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(gray, (target_width, new_h), interpolation=interp)


def _estimate_pan_shift_px(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Estimate normalized horizontal/vertical shift in pixels at 320px width."""
    a = cv2.resize(prev_gray, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(curr_gray, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    win = cv2.createHanningWindow((320, 180), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a * win, b * win)
    if response < 0.08:
        # Low correlation means either radical jump or major motion blur
        mad = float(np.mean(np.abs(a - b)))
        return min(160.0, mad * 2.5)
    # Scale back to 640px reference width
    return float(np.hypot(dx, dy) * 2.0)


def analyze_frame_quality(
    img_bgr: np.ndarray,
    frame_id: str,
    timestamp_s: float,
    tracker: Optional[FrameTrackerState] = None,
    *,
    blur_threshold: float = 42.0,
    dark_threshold: float = 42.0,
    glare_ratio_threshold: float = 0.085,
    pan_speed_threshold: float = 135.0,
) -> tuple[FrameQualityReport, float]:
    """Compute deterministic focus, brightness, glare, and pan speed metrics.

    Returns (FrameQualityReport, novelty_score 0..1 relative to last saved keyframe).
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    norm_gray = _resize_to_width(gray, target_width=640)

    # Sharpness via Laplacian variance on standardized 640px frame
    lap_var = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
    mean_luma = float(np.mean(norm_gray))

    # Glare detection: bright low-saturation pixels (specular sheen on jackets/glass)
    hsv = cv2.cvtColor(_resize_to_width(img_bgr, 640), cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]
    glare_mask = (v_chan >= 246) & (s_chan <= 32)
    overexposed_ratio = float(np.mean(glare_mask))

    pan_speed_px = 0.0
    novelty_score = 1.0
    small = cv2.resize(norm_gray, (160, 90), interpolation=cv2.INTER_AREA)

    if tracker is not None:
        if tracker.prev_small_gray is not None:
            dt = max(0.1, timestamp_s - tracker.prev_timestamp_s)
            shift_px = _estimate_pan_shift_px(tracker.prev_small_gray, norm_gray)
            pan_speed_px = float(shift_px / dt)
        tracker.prev_small_gray = norm_gray
        tracker.prev_timestamp_s = timestamp_s

        if tracker.last_saved_small_gray is not None:
            # Structural difference vs last saved keyframe
            diff = np.mean(np.abs(small.astype(np.float32) - tracker.last_saved_small_gray.astype(np.float32))) / 255.0
            novelty_score = float(min(1.0, diff * 4.5))

    is_blurry = lap_var < blur_threshold
    is_too_dark = mean_luma < dark_threshold
    has_glare = overexposed_ratio > glare_ratio_threshold
    is_panning_fast = pan_speed_px > pan_speed_threshold

    # Composite quality score in [0, 1]
    sharpness_norm = min(1.0, lap_var / 140.0)
    luma_penalty = 0.0 if 50 <= mean_luma <= 215 else 0.25
    glare_penalty = min(0.4, overexposed_ratio * 2.5)
    pan_penalty = min(0.45, max(0.0, (pan_speed_px - 80.0) / 220.0))
    quality_score = float(max(0.0, min(1.0, sharpness_norm - luma_penalty - glare_penalty - pan_penalty)))

    hints: list[str] = []
    if is_panning_fast:
        hints.append("Pan slower — motion blur makes spines unreadable.")
    elif is_blurry:
        hints.append("Hold steady for 1 second — frame is out of focus or blurry.")
    if is_too_dark:
        hints.append("Too dark — step closer or add room light.")
    if has_glare:
        hints.append("Glare on glossy covers or glass — tilt camera angle slightly.")

    report = FrameQualityReport(
        frame_id=frame_id,
        timestamp_s=round(timestamp_s, 2),
        width=w,
        height=h,
        laplacian_var=round(lap_var, 2),
        mean_luma=round(mean_luma, 1),
        overexposed_ratio=round(overexposed_ratio, 4),
        pan_speed_px=round(pan_speed_px, 1),
        is_blurry=is_blurry,
        has_glare=has_glare,
        is_too_dark=is_too_dark,
        is_panning_fast=is_panning_fast,
        quality_score=round(quality_score, 3),
        guidance_hint=" ".join(hints) if hints else "Clear capture.",
    )
    return report, novelty_score


def should_persist_keyframe(
    report: FrameQualityReport,
    novelty_score: float,
    tracker: FrameTrackerState,
    *,
    min_interval_s: float = 1.6,
    force: bool = False,
) -> bool:
    """Decide whether a frame is worth saving as a high-res keyframe for inventory & room stitching."""
    if force:
        return True
    dt_saved = report.timestamp_s - tracker.last_saved_timestamp_s
    if dt_saved < min_interval_s:
        return False
    # Never auto-select severely motion-blurred frames unless forced
    if report.is_panning_fast and dt_saved < 4.5:
        return False
    if report.quality_score >= 0.35 and (novelty_score >= 0.14 or dt_saved >= 3.8):
        return True
    if dt_saved >= 6.0:
        return True
    return False
