"""FastAPI server for the Library Contents Claim Agent (RISD Studio UI + Gemini Live WebSocket)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import logging
import os
import secrets
import shutil
import time
import uuid
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agent_orchestrator import (
    SweepSession,
    apply_voice_override_action,
    finalize_sweep_packet,
    ingest_incoming_frame,
    process_keyframe_incremental,
    refresh_live_inventory,
)
from app.config import LOCALES, SESSIONS_DIR, get_locale, get_model_settings
from app.live_tools import TOOL_NAMES, build_live_config, tool_headline
from app.live_transports import run_openai_realtime_bridge, run_turn_voice_vision_bridge
from app.llm_provider import check_ollama_health, detect_provider_status
from app.packet import enforce_price_integrity_and_compute_totals, render_risd_html_report, render_risd_pdf_report
from app.schemas import ClaimPacket, SweepMetadata

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)

SESSION_TTL = 45 * 60
MAX_SESSIONS = 32
MAX_MESSAGE_BYTES = 1_800_000
FRAME_MAX_AGE_SECONDS = 12.0

_GENAI_CLIENT = None
sessions: dict[str, SweepSession] = {}


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return ["http://127.0.0.1:4177", "http://localhost:4177"]


def _has_api_key() -> bool:
    return detect_provider_status().has_key


def _client():
    global _GENAI_CLIENT
    status = detect_provider_status()
    if status.provider != "gemini" or not status.has_key:
        return None
    if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    if _GENAI_CLIENT is None:
        from google import genai

        _GENAI_CLIENT = genai.Client()
    return _GENAI_CLIENT


app = FastAPI(title="Library Contents Claim Agent — RISD Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins() if "*" not in _cors_origins() else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateSessionRequest(BaseModel):
    country: str = "US"
    currency: str = "USD"
    device: str = "browser-camera"


class OverrideRequest(BaseModel):
    action: str
    target: str = ""
    value: str = ""


def _allowed_client(host: str, client_host: str | None) -> bool:
    if os.getenv("ALLOW_LAN_CLIENTS", "false").strip().lower() == "true":
        return True
    hostname = (host or "").split(":")[0]
    if hostname in {"localhost", "127.0.0.1", "testserver"}:
        return True
    return client_host in {"127.0.0.1", "::1", "testclient"}


def _owned_session(session_id: str, owner: str | None) -> SweepSession:
    session = sessions.get(session_id)
    if not session or session.deleted:
        raise HTTPException(404, "Sweep session not found or expired.")
    if owner and not secrets.compare_digest(session.owner, owner):
        raise HTTPException(404, "Sweep session not found or expired.")
    if not owner and session.owner:
        raise HTTPException(404, "Sweep session owner cookie missing.")
    session.updated_at = time.monotonic()
    return session


async def _discard_session(session: SweepSession) -> None:
    session.deleted = True
    sessions.pop(session.session_id, None)
    if session.live_socket:
        with contextlib.suppress(Exception):
            await session.live_socket.close(code=1000)
    for t in list(session.tasks):
        t.cancel()
    if session.tasks:
        await asyncio.gather(*list(session.tasks), return_exceptions=True)


def _session_ui_state(session: SweepSession) -> dict[str, Any]:
    """Serialize live sweep state for the RISD Studio UI, computing totals deterministically."""
    refresh_live_inventory(session)
    if session.final_packet is not None:
        packet = session.final_packet
    else:
        draft = ClaimPacket(
            sweep=SweepMetadata(
                id=session.session_id,
                captured_at=session.captured_at,
                device=session.device,
                duration_s=round(max(0.0, time.monotonic() - session.started_monotonic), 1),
                country=session.country,
                currency=session.currency,
                live_model=session.live_model,
                vision_model=str(get_model_settings()["vision_model"]),
            ),
            room=session.room,
            books=session.deduped_books,
            items=session.deduped_items,
        )
        packet = enforce_price_integrity_and_compute_totals(draft)

    return {
        "session_id": session.session_id,
        "country": session.country,
        "currency": session.currency,
        "calibration": session.calibration.to_dict() if session.calibration else None,
        "last_quality": session.last_quality.model_dump() if session.last_quality else None,
        "keyframes_count": len(session.keyframes),
        "keyframes_processed": sum(1 for k in session.keyframes if k.processed),
        "transcript": session.transcript,
        "tool_activity": session.tool_activity[-16:],
        "packet": packet.model_dump(),
        "finalized": session.final_packet is not None,
    }


def _append_turn(session: SweepSession, speaker: str, text: str, turn_id: str | None = None) -> str:
    clean = (text or "").strip()[:8000]
    tid = turn_id or uuid.uuid4().hex
    if any(t.get("id") == tid for t in session.transcript):
        return tid
    session.transcript.append({"id": tid, "speaker": speaker, "text": clean})
    session.updated_at = time.monotonic()
    return tid


@app.get("/api/health")
async def health() -> dict[str, Any]:
    status = detect_provider_status()
    ollama_info = await check_ollama_health(status.vision_model) if status.provider == "ollama" else None
    return {
        "ok": True,
        "has_api_key": status.has_key,
        "provider": status.provider,
        "live_mode": status.live_mode,
        "live_model": status.realtime_model,
        "vision_model": status.vision_model,
        "search_backend": status.search_backend,
        "stt_backend": status.stt_backend,
        "tts_backend": status.tts_backend,
        "ollama": ollama_info,
        "tools": TOOL_NAMES,
        "locales": [{"code": k, "name": v.country_name, "currency": v.currency} for k, v in LOCALES.items()],
    }


@app.get("/api/calibration/aruco.svg")
def aruco_marker_svg(marker_id: int = 0, size_cm: float = 10.0) -> Response:
    """Return a printable 10x10cm (or custom) SVG ArUco DICT_4X4_50 calibration target."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    grid = cv2.aruco.generateImageMarker(dictionary, max(0, min(49, marker_id)), 6)
    # 6x6 cells including 1-cell black border
    cell_rects = []
    for r in range(6):
        for c in range(6):
            if grid[r, c] == 0:
                cell_rects.append(f'<rect x="{c}" y="{r}" width="1" height="1" fill="#0B0B0C" />')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_cm}cm" height="{size_cm + 1.2}cm" viewBox="-0.5 -0.5 7 8.2">'
        f'<rect x="-0.5" y="-0.5" width="7" height="8.2" fill="#FFFFFF" stroke="#0B0B0C" stroke-width="0.06" />'
        f'<g>{"".join(cell_rects)}</g>'
        f'<text x="3" y="6.9" text-anchor="middle" font-family="monospace" font-size="0.42" fill="#0B0B0C">'
        f'RISD CALIBRATION TARGET · ARUCO ID {marker_id} · {size_cm:g}x{size_cm:g} CM</text>'
        f'</svg>'
    )
    return Response(svg, media_type="image/svg+xml")


@app.post("/api/sessions")
async def create_session(request: Request, response: Response, body: Optional[CreateSessionRequest] = None) -> dict[str, Any]:
    if not _allowed_client(request.headers.get("host", ""), request.client.host if request.client else None):
        raise HTTPException(403, "Local or allowed LAN access only.")
    if len(sessions) >= MAX_SESSIONS:
        # Evict oldest expired session
        oldest = min(sessions.values(), key=lambda s: s.updated_at)
        await _discard_session(oldest)

    req = body or CreateSessionRequest()
    loc = get_locale(req.country, req.currency)
    owner = request.cookies.get("sweep_owner") or secrets.token_urlsafe(24)
    sid = f"swp_{uuid.uuid4().hex[:10]}"
    session = SweepSession(
        session_id=sid,
        owner=owner,
        country=loc.country_code,
        currency=loc.currency,
        device=req.device,
    )
    _append_turn(
        session,
        "Agent",
        f"Ready in {loc.country_name} ({loc.currency}). Tap Talk + Camera, confirm your currency, show a scale reference once, and pan slowly across shelves then room walls.",
    )
    sessions[sid] = session
    response.set_cookie(
        "sweep_owner",
        owner,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL,
        secure=request.url.scheme == "https",
    )
    return {
        "session_id": sid,
        "has_api_key": _has_api_key(),
        "state": _session_ui_state(session),
    }


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, request: Request) -> dict[str, Any]:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    return {"session_id": session.session_id, "has_api_key": _has_api_key(), "state": _session_ui_state(session)}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, bool]:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    await _discard_session(session)
    return {"deleted": True}


@app.post("/api/sessions/{session_id}/override")
def apply_override_endpoint(session_id: str, body: OverrideRequest, request: Request) -> dict[str, Any]:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    res = apply_voice_override_action(session, body.action, body.target, body.value)
    return {"result": res, "state": _session_ui_state(session)}


@app.post("/api/sessions/{session_id}/frame")
async def upload_single_frame(
    session_id: str,
    request: Request,
    file: UploadFile = File(...),
    zone_label: str = Form("manual"),
    process_now: bool = Form(True),
) -> dict[str, Any]:
    """Optional HTTP frame ingestion endpoint (useful for automated tests and direct capture)."""
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    data = await file.read()
    report, kf = await ingest_incoming_frame(session, data, high_res=True, zone_label=zone_label, force_save=True)
    proc_res = None
    if process_now and kf is not None:
        proc_res = await process_keyframe_incremental(session, kf, genai_client=_client())
    return {"quality": report.model_dump() if report else None, "processed": proc_res, "state": _session_ui_state(session)}


@app.post("/api/sessions/{session_id}/finalize")
async def finalize_session_endpoint(session_id: str, request: Request) -> dict[str, Any]:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    packet = await finalize_sweep_packet(session, genai_client=_client())
    return {"packet": packet.model_dump(), "state": _session_ui_state(session)}


@app.get("/api/sessions/{session_id}/packet.json")
def get_packet_json(session_id: str, request: Request) -> JSONResponse:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    state = _session_ui_state(session)
    return JSONResponse(state["packet"])


@app.get("/api/sessions/{session_id}/report.html")
def get_report_html(session_id: str, request: Request) -> HTMLResponse:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    state = _session_ui_state(session)
    pkt = ClaimPacket.model_validate(state["packet"])
    return HTMLResponse(render_risd_html_report(pkt))


@app.get("/api/sessions/{session_id}/report.pdf")
def get_report_pdf(session_id: str, request: Request) -> Response:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    state = _session_ui_state(session)
    pkt = ClaimPacket.model_validate(state["packet"])
    pdf_bytes = render_risd_pdf_report(pkt)
    return Response(
        pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{session.session_id}_claim_report.pdf"'},
    )


@app.get("/api/sessions/{session_id}/packet")
def download_packet_zip(session_id: str, request: Request) -> Response:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    state = _session_ui_state(session)
    pkt = ClaimPacket.model_validate(state["packet"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("claim_packet.json", json.dumps(pkt.model_dump(), indent=2))
        zf.writestr("claim_report.html", render_risd_html_report(pkt))
        zf.writestr("claim_report.pdf", render_risd_pdf_report(pkt))
        for kf in session.keyframes:
            if kf.abs_path.exists():
                zf.write(kf.abs_path, arcname=kf.frame_ref)
        crops_dir = session.session_dir / "crops"
        if crops_dir.exists():
            for cp in crops_dir.glob("*.jpg"):
                zf.write(cp, arcname=f"crops/{cp.name}")
    return Response(
        buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{session.session_id}_claim_packet.zip"'},
    )


@app.get("/api/sessions/{session_id}/frames/{filename}")
def serve_saved_frame(session_id: str, filename: str, request: Request) -> FileResponse:
    session = _owned_session(session_id, request.cookies.get("sweep_owner"))
    safe_name = Path(filename).name
    target = (session.session_dir / "frames" / safe_name).resolve()
    if not target.exists() or target.parent != (session.session_dir / "frames").resolve():
        raise HTTPException(404, "Frame not found.")
    return FileResponse(target, media_type="image/jpeg")


@app.websocket("/ws/live")
async def live_sweep_ws(websocket: WebSocket) -> None:
    sid = websocket.query_params.get("session_id", "")
    owner = websocket.cookies.get("sweep_owner")
    try:
        session = _owned_session(sid, owner)
    except HTTPException:
        await websocket.close(code=1008)
        return

    if session.live_socket is not None:
        await websocket.close(code=1008)
        return
    session.live_socket = websocket
    await websocket.accept()

    send_lock = asyncio.Lock()
    tasks: set[asyncio.Task[Any]] = set()
    tool_tasks: dict[str, asyncio.Task[Any]] = {}
    pending = {"Claimant": {"id": uuid.uuid4().hex, "text": ""}, "Agent": {"id": uuid.uuid4().hex, "text": ""}}
    last_cv_alert_at = 0.0

    async def send(payload: dict[str, Any]) -> None:
        if session.deleted:
            return
        async with send_lock:
            await websocket.send_json({**payload, "session_id": session.session_id})

    def track(task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        tasks.add(task)
        session.tasks.add(task)

        def _done(done_task: asyncio.Task[Any]) -> None:
            tasks.discard(done_task)
            session.tasks.discard(done_task)

        task.add_done_callback(_done)
        return task

    async def publish_tool(entry: dict[str, Any]) -> None:
        session.tool_activity = [x for x in session.tool_activity if x["id"] != entry["id"]] + [dict(entry)]
        session.tool_activity = session.tool_activity[-30:]
        await send({"type": "tool", **entry})

    async def finalize_turn(speaker: str) -> None:
        t = pending[speaker]
        if not t["text"].strip():
            return
        _append_turn(session, speaker, t["text"], t["id"])
        await send({"type": "transcript", "speaker": speaker, "text": t["text"], "id": t["id"], "final": True})
        pending[speaker] = {"id": uuid.uuid4().hex, "text": ""}

    async def run_keyframe_and_push_state(kf: Any) -> dict[str, Any]:
        res = await process_keyframe_incremental(session, kf, genai_client=_client())
        await send({"type": "state", "state": _session_ui_state(session)})
        return res

    async def execute_tool(fc: Any, live_session: Any) -> None:
        from google.genai import types

        started = time.monotonic()
        name = str(fc.name or "")
        args = dict(fc.args or {})
        call_id = str(fc.id or uuid.uuid4().hex)
        entry = {
            "id": call_id,
            "name": name,
            "args": args,
            "phase": "running",
            "headline": tool_headline(name, args, None),
        }
        await publish_tool(entry)
        urgent = False
        try:
            if name == "capture_shelf_keyframe":
                if session.latest_frame_bytes is None or time.monotonic() - session.latest_frame_at > FRAME_MAX_AGE_SECONDS:
                    result = {"captured": False, "message": "No fresh camera frame available."}
                else:
                    zone = str(args.get("zone_label") or "shelf")
                    _, kf = await ingest_incoming_frame(
                        session,
                        session.latest_frame_bytes,
                        high_res=True,
                        zone_label=zone,
                        force_save=True,
                    )
                    if kf is not None:
                        kf.is_wall_overview = bool(args.get("is_wall_overview", False))
                        proc = await run_keyframe_and_push_state(kf)
                        result = {"captured": True, **proc}
                        urgent = bool(proc.get("needs_art_confirmation"))
                    else:
                        result = {"captured": False, "message": "Frame decode failed."}
            elif name == "apply_voice_override":
                result = apply_voice_override_action(
                    session,
                    str(args.get("action") or ""),
                    str(args.get("target") or ""),
                    str(args.get("value") or ""),
                )
                await send({"type": "state", "state": _session_ui_state(session)})
            elif name == "request_scale_reference":
                result = {"requested": True, "preferred_type": str(args.get("preferred_type") or "credit_card")}
            elif name == "finalize_claim_packet":
                packet = await finalize_sweep_packet(session, genai_client=_client())
                await send({"type": "state", "state": _session_ui_state(session)})
                await send({"type": "packet_ready", "packet": packet.model_dump()})
                result = {
                    "finalized": True,
                    "book_count": packet.totals.book_count,
                    "books_identified": packet.totals.books_identified,
                    "books_unidentified": packet.totals.books_unidentified,
                    "shelf_run_m": packet.totals.shelf_run_m,
                    "books_replacement_cost": packet.totals.books_replacement_cost,
                    "books_used_value": packet.totals.books_used_value,
                    "currency": packet.sweep.currency,
                    "floor_area_m2": packet.room.floor_area_m2,
                    "wall_area_m2": packet.room.wall_area_m2,
                    "shelved_wall_area_m2": packet.room.shelved_wall_area_m2,
                    "review_queue_count": len(packet.review_queue),
                }
                urgent = True
            else:
                result = {"error": f"Unknown tool: {name}"}
        except asyncio.CancelledError:
            entry.update(phase="cancelled", headline="Cancelled")
            with contextlib.suppress(Exception):
                await publish_tool(entry)
            raise
        except Exception as exc:
            logger.exception("Live tool %s failed", name)
            result = {"error": f"{name} failed: {exc}"}

        scheduling = types.FunctionResponseScheduling.INTERRUPT if urgent else types.FunctionResponseScheduling.WHEN_IDLE
        entry.update(
            phase="error" if "error" in result else "done",
            headline=result.get("error") or tool_headline(name, args, result),
            duration_ms=int((time.monotonic() - started) * 1000),
            result=result,
        )
        await publish_tool(entry)
        await live_session.send_tool_response(
            function_responses=[types.FunctionResponse(id=call_id, name=name, response=result, scheduling=scheduling)]
        )

    async def launch_tool(fc: Any, live_session: Any) -> None:
        cid = str(fc.id or uuid.uuid4().hex)
        if cid in tool_tasks:
            return
        t = track(asyncio.create_task(execute_tool(fc, live_session)))
        tool_tasks[cid] = t
        t.add_done_callback(lambda _, key=cid: tool_tasks.pop(key, None))

    provider_status = detect_provider_status()
    if not provider_status.has_key:
        await send({
            "type": "error",
            "message": "No API key configured in .env. Set OPENAI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY.",
        })
        await websocket.close(code=1008)
        session.live_socket = None
        return

    if provider_status.live_mode == "openai_realtime":
        try:
            ran = await run_openai_realtime_bridge(
                websocket,
                session,
                send_fn=send,
                append_turn_fn=_append_turn,
                state_fn=_session_ui_state,
            )
            if not ran:
                await run_turn_voice_vision_bridge(
                    websocket,
                    session,
                    send_fn=send,
                    append_turn_fn=_append_turn,
                    state_fn=_session_ui_state,
                )
        finally:
            session.live_socket = None
            with contextlib.suppress(Exception):
                await websocket.close()
        return

    if provider_status.live_mode == "turn_voice_vision":
        try:
            await run_turn_voice_vision_bridge(
                websocket,
                session,
                send_fn=send,
                append_turn_fn=_append_turn,
                state_fn=_session_ui_state,
            )
        finally:
            session.live_socket = None
            with contextlib.suppress(Exception):
                await websocket.close()
        return

    from google.genai import types

    settings = get_model_settings()
    live_config = build_live_config(country=session.country, currency=session.currency)
    client = _client()

    # Try configured live models with clean fallback
    connected_ctx = None
    live_session = None
    last_err: Optional[Exception] = None
    for candidate_model in settings["live_fallbacks"]:
        try:
            ctx = client.aio.live.connect(model=str(candidate_model), config=live_config)
            live_session = await ctx.__aenter__()
            connected_ctx = ctx
            session.live_model = str(candidate_model)
            break
        except Exception as exc:
            last_err = exc
            logger.warning("Live model %s unavailable, trying fallback: %s", candidate_model, exc)

    if live_session is None or connected_ctx is None:
        await send({"type": "error", "message": f"Failed to connect to Gemini Live API: {last_err}"})
        await websocket.close(code=1011)
        session.live_socket = None
        return

    try:
        await send({"type": "session", "model": session.live_model, "tools": TOOL_NAMES})
        await send({"type": "state", "state": _session_ui_state(session)})
        await send({"type": "ready"})

        async def client_to_gemini() -> None:
            nonlocal last_cv_alert_at
            windows = {"text": deque(), "audio": deque(), "video": deque(), "keyframe": deque()}
            while True:
                raw = await websocket.receive_text()
                if len(raw) > MAX_MESSAGE_BYTES:
                    continue
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "close":
                    await finalize_turn("Claimant")
                    await finalize_turn("Agent")
                    return
                if kind == "locale":
                    apply_voice_override_action(
                        session,
                        "set_locale",
                        str(msg.get("country") or session.country),
                        str(msg.get("currency") or session.currency),
                    )
                    await send({"type": "state", "state": _session_ui_state(session)})
                    await live_session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part(text=f"LOCALE UPDATE: country={session.country}, currency={session.currency}.")],
                        ),
                        turn_complete=False,
                    )
                    continue
                if kind not in windows:
                    continue

                now = time.monotonic()
                win = windows[kind]
                limit = 100 if kind == "audio" else 15
                while win and now - win[0] >= 1.0:
                    win.popleft()
                if len(win) >= limit:
                    continue
                win.append(now)

                if kind == "text":
                    text = str(msg.get("text") or "").strip()
                    if not text:
                        continue
                    tid = str(msg.get("id") or uuid.uuid4().hex)
                    _append_turn(session, "Claimant", text, tid)
                    await send({"type": "transcript", "speaker": "Claimant", "text": text, "id": tid, "final": True})
                    await live_session.send_client_content(
                        turns=types.Content(role="user", parts=[types.Part(text=text)]),
                        turn_complete=True,
                    )
                elif kind in {"video", "keyframe"}:
                    b64 = msg.get("data") or ""
                    data = base64.b64decode(b64)
                    if not data.startswith(b"\xff\xd8\xff"):
                        continue
                    yaw = msg.get("yaw_deg")
                    pitch = msg.get("pitch_deg")
                    is_hr = kind == "keyframe"
                    q_report, saved_kf = await ingest_incoming_frame(
                        session,
                        data,
                        yaw_deg=float(yaw) if yaw is not None else None,
                        pitch_deg=float(pitch) if pitch is not None else None,
                        high_res=is_hr,
                        zone_label=str(msg.get("zone_label") or "auto"),
                    )
                    if q_report is not None:
                        await send({"type": "quality", "quality": q_report.model_dump()})
                        if (q_report.is_blurry or q_report.has_glare or q_report.is_panning_fast or q_report.is_too_dark) and (now - last_cv_alert_at >= 5.0):
                            last_cv_alert_at = now
                            await live_session.send_client_content(
                                turns=types.Content(
                                    role="user",
                                    parts=[types.Part(text=f"CV QUALITY ALERT: {q_report.guidance_hint} (Do not log unreadable spines; ask user to adjust briefly).")],
                                ),
                                turn_complete=False,
                            )
                    if saved_kf is not None:
                        track(asyncio.create_task(run_keyframe_and_push_state(saved_kf)))
                    if kind == "video":
                        await live_session.send_realtime_input(video=types.Blob(data=data, mime_type="image/jpeg"))
                elif kind == "audio":
                    data = base64.b64decode(msg.get("data") or "")
                    if data and len(data) % 2 == 0:
                        await live_session.send_realtime_input(audio=types.Blob(data=data, mime_type="audio/pcm;rate=16000"))

        async def gemini_to_client() -> None:
            while True:
                async for response in live_session.receive():
                    if response.tool_call and response.tool_call.function_calls:
                        await finalize_turn("Claimant")
                        for fc in response.tool_call.function_calls:
                            await launch_tool(fc, live_session)
                    if response.tool_call_cancellation:
                        for cid in response.tool_call_cancellation.ids or []:
                            t = tool_tasks.get(str(cid))
                            if t:
                                t.cancel()
                    content = response.server_content
                    if not content:
                        continue
                    if content.interrupted:
                        await send({"type": "interrupted"})
                        await finalize_turn("Agent")
                    for spk, chunk in (("Claimant", content.input_transcription), ("Agent", content.output_transcription)):
                        if spk == "Agent" and content.interrupted:
                            continue
                        if chunk and chunk.text:
                            if spk == "Agent":
                                await finalize_turn("Claimant")
                            pending[spk]["text"] += chunk.text
                            await send({"type": "transcript", "speaker": spk, **pending[spk], "final": False})
                        if chunk and getattr(chunk, "finished", False):
                            await finalize_turn(spk)
                    if content.model_turn and not content.interrupted:
                        for part in content.model_turn.parts or []:
                            if part.inline_data and isinstance(part.inline_data.data, bytes):
                                mime = part.inline_data.mime_type or ""
                                if mime.startswith("audio/pcm"):
                                    await finalize_turn("Claimant")
                                    await send(
                                        {
                                            "type": "audio",
                                            "data": base64.b64encode(part.inline_data.data).decode("ascii"),
                                            "mime_type": mime,
                                        }
                                    )
                    if getattr(content, "turn_complete", False):
                        await finalize_turn("Claimant")
                        await finalize_turn("Agent")
                        await send({"type": "turn_complete"})

        pair = [track(asyncio.create_task(client_to_gemini())), track(asyncio.create_task(gemini_to_client()))]
        done, _ = await asyncio.wait(pair, timeout=20 * 60, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            t.result()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.exception("Live sweep WebSocket failed: %s", exc)
        with contextlib.suppress(Exception):
            await send({"type": "error", "message": f"Live connection closed: {exc}"})
    finally:
        for t in list(tasks):
            t.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)
        await connected_ctx.__aexit__(None, None, None)
        session.live_socket = None
        with contextlib.suppress(Exception):
            await websocket.close()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/index.html")
def index_alias() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/app.js")
def app_js() -> FileResponse:
    return FileResponse(STATIC_DIR / "app.js", media_type="text/javascript")


@app.get("/styles.css")
def styles_css() -> FileResponse:
    return FileResponse(STATIC_DIR / "styles.css", media_type="text/css")


@app.get("/risd-mark.svg")
def risd_svg() -> FileResponse:
    return FileResponse(STATIC_DIR / "risd-mark.svg", media_type="image/svg+xml")
