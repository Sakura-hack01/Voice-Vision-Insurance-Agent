"""End-to-end FastAPI API, frame persistence, override, packet ZIP export, and WebSocket safety tests."""

from __future__ import annotations

import io
import json
import os
import zipfile
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.server import app, sessions


def _make_aruco_shelf_jpeg() -> bytes:
    img = np.full((600, 800, 3), 240, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 100)
    img[60:160, 60:160] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(img, (220, 180), (260, 420), (30, 60, 150), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_session_lifecycle_frame_upload_and_packet_zip():
    sessions.clear()
    with patch.dict(os.environ, {"LLM_PROVIDER": "none"}, clear=False), TestClient(app, base_url="http://127.0.0.1:4177") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 200
        assert "RISD CALIBRATION TARGET" in client.get("/api/calibration/aruco.svg").text

        created = client.post("/api/sessions", json={"country": "GB", "currency": "GBP"})
        assert created.status_code == 200
        sid = created.json()["session_id"]
        assert created.json()["state"]["currency"] == "GBP"

        # Upload a synthetic frame containing an ArUco marker
        jpg = _make_aruco_shelf_jpeg()
        up = client.post(
            f"/api/sessions/{sid}/frame",
            files={"file": ("shelf1.jpg", jpg, "image/jpeg")},
            data={"zone_label": "shelf_1", "process_now": "true"},
        )
        assert up.status_code == 200
        st = up.json()["state"]
        assert st["keyframes_count"] == 1
        assert st["calibration"]["scale_method"].startswith("aruco_marker")

        # Saved frame must be fetchable by URL
        frame_res = client.get(f"/api/sessions/{sid}/frames/frame_0001_t000s.jpg")
        assert frame_res.status_code == 200
        assert frame_res.content.startswith(b"\xff\xd8\xff")

        # Voice override endpoint (confirm print / locale)
        ov = client.post(f"/api/sessions/{sid}/override", json={"action": "set_locale", "target": "US", "value": "USD"})
        assert ov.status_code == 200
        assert ov.json()["state"]["currency"] == "USD"

        # Finalize packet & download ZIP
        fin = client.post(f"/api/sessions/{sid}/finalize")
        assert fin.status_code == 200
        pkt_json = client.get(f"/api/sessions/{sid}/packet.json").json()
        assert pkt_json["sweep"]["currency"] == "USD"

        html_rep = client.get(f"/api/sessions/{sid}/report.html")
        assert html_rep.status_code == 200
        assert "Library Contents Claim Dossier" in html_rep.text

        pdf_rep = client.get(f"/api/sessions/{sid}/report.pdf")
        assert pdf_rep.status_code == 200
        assert pdf_rep.content.startswith(b"%PDF")

        z_res = client.get(f"/api/sessions/{sid}/packet")
        assert z_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(z_res.content)) as zf:
            names = set(zf.namelist())
            assert {"claim_packet.json", "claim_report.html", "claim_report.pdf", "frames/frame_0001_t000s.jpg"} <= names
            parsed = json.loads(zf.read("claim_packet.json"))
            assert parsed["sweep"]["id"] == sid

        # Owner cookie isolation check
        with TestClient(app, base_url="http://127.0.0.1:4177") as intruder:
            assert intruder.get(f"/api/sessions/{sid}").status_code == 404

        assert client.delete(f"/api/sessions/{sid}").status_code == 200
    sessions.clear()


def test_github_pages_cors_aruco_static_and_header_owner():
    sessions.clear()
    pages_origin = "https://sakura-hack01.github.io"
    with patch.dict(os.environ, {"LLM_PROVIDER": "none"}, clear=False), TestClient(app, base_url="http://127.0.0.1:4177") as client:
        svg_res = client.get("/aruco_10cm.svg")
        assert svg_res.status_code == 200
        assert "RISD CALIBRATION TARGET" in svg_res.text
        assert client.get("/browser_engine.js").status_code == 200
        mc = client.get("/multi_country_10_books.json")
        assert mc.status_code == 200
        assert len(mc.json()) == 10

        cors_res = client.get("/api/health", headers={"Origin": pages_origin})
        assert cors_res.status_code == 200
        assert cors_res.headers.get("access-control-allow-origin") == pages_origin

        created = client.post("/api/sessions", json={"country": "US", "currency": "USD"}, headers={"Origin": pages_origin})
        assert created.status_code == 200
        payload = created.json()
        sid = payload["session_id"]
        owner_token = payload["owner_token"]
        assert owner_token

        with TestClient(app, base_url="http://127.0.0.1:4177") as remote_client:
            assert remote_client.get(f"/api/sessions/{sid}").status_code == 404
            assert remote_client.get(f"/api/sessions/{sid}", headers={"X-Sweep-Owner": "wrong-token"}).status_code == 404
            ok_res = remote_client.get(
                f"/api/sessions/{sid}",
                headers={"Origin": pages_origin, "X-Sweep-Owner": owner_token},
            )
            assert ok_res.status_code == 200
            assert ok_res.headers.get("access-control-allow-origin") == pages_origin

        assert client.delete(f"/api/sessions/{sid}").status_code == 200
    sessions.clear()
