"""Synthetic computer-vision accuracy tests for metric calibration and single-sweep room geometry."""

from __future__ import annotations

import cv2
import numpy as np

from app.calibration import (
    MetricCalibration,
    calibrate_from_book_trim_anchors,
    calibrate_from_stated_shelf,
    detect_aruco_calibration,
    detect_reference_rectangle,
    measure_bbox_metric,
)
from app.room_geometry import SweepWallObservation, compute_room_geometry
from app.schemas import DimensionsCm, NonBookItem


def test_aruco_calibration_and_book_measurement_within_3pct():
    # Create a crisp synthetic 1200x900 canvas where 10 px == 1 cm (0.1 cm/px)
    canvas = np.full((900, 1200, 3), 235, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # 10 cm marker = 100x100 px
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 100)
    marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    canvas[120:220, 120:220] = marker_bgr

    cal = detect_aruco_calibration(canvas, marker_size_cm=10.0, frame_ref="frames/f1.jpg")
    assert cal is not None
    assert cal.scale_method.startswith("aruco_marker")
    assert cal.confidence >= 0.9

    # Test measuring a known 24.0 cm tall x 3.2 cm thick book spine (240 px x 32 px)
    ymin = int(round(300 * 1000 / 900))
    ymax = int(round(540 * 1000 / 900))
    xmin = int(round(400 * 1000 / 1200))
    xmax = int(round(432 * 1000 / 1200))
    h_cm, t_cm = measure_bbox_metric([ymin, xmin, ymax, xmax], 1200, 900, cal, "vertical")
    assert abs(h_cm - 24.0) / 24.0 < 0.03
    assert abs(t_cm - 3.2) / 3.2 < 0.05


def test_a4_reference_object_calibration_within_5pct():
    # Dark textured backdrop with crisp white A4 sheet (21.0 x 29.7 cm at 10 px/cm -> 210 x 297 px)
    canvas = np.full((800, 1000, 3), 45, dtype=np.uint8)
    cv2.rectangle(canvas, (150, 150), (360, 447), (252, 252, 252), -1)

    cal = detect_reference_rectangle(canvas, object_type="a4_sheet", frame_ref="frames/f2.jpg")
    assert cal is not None
    assert "a4_sheet" in cal.scale_method
    assert abs(cal.cm_per_px_x - 0.1) / 0.1 < 0.05
    assert abs(cal.cm_per_px_y - 0.1) / 0.1 < 0.05


def test_book_trim_anchor_rejects_outlier():
    anchors = [
        {"title": "Book A", "catalog_height_cm": 23.0, "bbox_norm": [100, 100, 330, 130]},  # 230 px in 1000px -> 0.1 cm/px
        {"title": "Book B", "catalog_height_cm": 21.0, "bbox_norm": [100, 140, 310, 170]},  # 210 px in 1000px -> 0.1 cm/px
        {"title": "Outlier", "catalog_height_cm": 22.0, "bbox_norm": [100, 200, 150, 230]}, # wrong box -> 0.44 cm/px
    ]
    cal = calibrate_from_book_trim_anchors(anchors, img_height_px=1000, frame_ref="frames/f3.jpg")
    assert cal is not None
    assert abs(cal.cm_per_px_y - 0.1) < 0.015


def test_stated_shelf_width_calibration():
    canvas = np.full((800, 1000, 3), 210, dtype=np.uint8)
    cv2.rectangle(canvas, (100, 80), (900, 720), (140, 100, 70), 8)
    cal = calibrate_from_stated_shelf(canvas, shelf_width_cm=80.0, shelf_bbox_norm=[100, 100, 900, 900], frame_ref="frames/f4.jpg")
    assert cal is not None
    assert abs(cal.cm_per_px_x - 0.1) < 0.01


def test_rectangular_room_surface_area_within_pass_bars():
    # True room: 4.5m x 3.2m x 2.7m -> Floor 14.4 m2, Wall perimeter 15.4m * 2.7m = 41.58 m2
    cal_long = MetricCalibration("aruco_marker", cm_per_px_x=0.45, cm_per_px_y=0.35, confidence=0.95)
    cal_short = MetricCalibration("aruco_marker", cm_per_px_x=0.32, cm_per_px_y=0.35, confidence=0.95)

    obs = [
        SweepWallObservation("f1.jpg", 5.0, 1000, 800, yaw_deg=0.0, calibration=cal_long, ceiling_y_norm=20, floor_y_norm=984, wall_left_x_norm=0, wall_right_x_norm=1000),
        SweepWallObservation("f2.jpg", 15.0, 1000, 800, yaw_deg=90.0, calibration=cal_short, ceiling_y_norm=20, floor_y_norm=984, wall_left_x_norm=0, wall_right_x_norm=1000),
        SweepWallObservation("f3.jpg", 25.0, 1000, 800, yaw_deg=180.0, calibration=cal_long, ceiling_y_norm=20, floor_y_norm=984, wall_left_x_norm=0, wall_right_x_norm=1000),
        SweepWallObservation("f4.jpg", 35.0, 1000, 800, yaw_deg=270.0, calibration=cal_short, ceiling_y_norm=20, floor_y_norm=984, wall_left_x_norm=0, wall_right_x_norm=1000),
    ]
    shelves = [
        NonBookItem(id="s1", category="shelving", dimensions_cm=DimensionsCm(w=160, h=200, d=28)),
        NonBookItem(id="s2", category="shelving", dimensions_cm=DimensionsCm(w=80, h=200, d=28)),
    ]
    room = compute_room_geometry(obs, shelves, fallback_calibration=cal_long)
    assert room.shape_type == "rectangle"
    assert abs(room.floor_area_m2 - 14.4) / 14.4 < 0.05
    assert abs(room.wall_area_m2 - 41.58) / 41.58 < 0.05
    assert abs(room.shelved_wall_area_m2 - 4.8) < 0.05
    assert "<svg" in room.svg_floorplan


def test_l_shaped_non_rectangular_room():
    # 6-wall L-shaped room: 5m, 4m, 2m, 2m, 3m, 2m -> true area = 5*2 + 2*2 = 14.0 m2 (or 5*4 - 3*2 = 14 m2)
    lengths = [5.0, 4.0, 2.0, 2.0, 3.0, 2.0]
    yaws = [0.0, 90.0, 180.0, 270.0, 180.0, 270.0]
    obs = []
    for i, (L, y) in enumerate(zip(lengths, yaws), start=1):
        cal = MetricCalibration("aruco_marker", cm_per_px_x=L * 0.1, cm_per_px_y=0.35, confidence=0.92)
        obs.append(
            SweepWallObservation(
                f"w{i}.jpg",
                float(i * 10),
                1000,
                800,
                yaw_deg=y,
                wall_id_hint=f"wall_{i}",
                calibration=cal,
                ceiling_y_norm=20,
                floor_y_norm=984,
                wall_left_x_norm=0,
                wall_right_x_norm=1000,
            )
        )
    room = compute_room_geometry(obs, [])
    assert room.shape_type == "L_shape"
    assert abs(room.floor_area_m2 - 14.0) / 14.0 < 0.10
    assert "Shoelace" in room.shape_handling
