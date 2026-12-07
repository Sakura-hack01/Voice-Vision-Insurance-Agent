"""Multi-provider live voice-and-vision bridges (Gemini Live, OpenAI Realtime, and Universal Turn Voice+Vision)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import time
import uuid
from collections import deque
from typing import Any, Callable, Optional

import numpy as np
import websockets

from app.agent_orchestrator import (
    SweepSession,
    apply_voice_override_action,
    finalize_sweep_packet,
    ingest_incoming_frame,
    process_keyframe_incremental,
)
from app.config import get_model_settings
from app.live_tools import SYSTEM_INSTRUCTION, TOOL_NAMES, build_live_config, tool_headline
from app.llm_provider import (
    _OPENAI_STYLE_PROVIDERS,
    _openai_client,
    detect_provider_status,
    ollama_chat_json,
    synthesize_pcm24_speech,
    transcribe_pcm16_audio,
)

logger = logging.getLogger(__name__)
MAX_MESSAGE_BYTES = 1_800_000
FRAME_MAX_AGE_SECONDS = 12.0


def _resample_pcm16_16k_to_24k(pcm16_bytes: bytes) -> bytes:
    """Resample mono 16-bit PCM from 16 kHz (browser mic) to 24 kHz (OpenAI Realtime)."""
    if not pcm16_bytes:
        return b""
    samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32)
    if len(samples) < 2:
        return pcm16_bytes
    out_len = int(round(len(samples) * 1.5))
    xp = np.linspace(0.0, len(samples) - 1, num=len(samples))
    x_new = np.linspace(0.0, len(samples) - 1, num=out_len)
    resampled = np.clip(np.interp(x_new, xp, samples), -32768, 32767).astype(np.int16)
    return resampled.tobytes()


def _openai_realtime_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": "capture_shelf_keyframe",
            "description": "Save and inspect the current high-resolution camera frame to extract book spines, non-book items, calibration targets, and wall geometry.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_label": {"type": "string", "description": "e.g. 'unit_1_shelves' or 'wall_north'"},
                    "visual_note": {"type": "string", "description": "Short sentence on what is visible."},
                    "is_wall_overview": {"type": "boolean"},
                },
                "required": ["zone_label"],
            },
        },
        {
            "type": "function",
            "name": "apply_voice_override",
            "description": "Apply a spoken correction, confirmation, locale change, shelf width, or exclusion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "set_locale",
                            "set_shelf_width_cm",
                            "mark_first_edition",
                            "mark_signed",
                            "exclude_shelf",
                            "exclude_item",
                            "confirm_print",
                            "confirm_original_art",
                        ],
                    },
                    "target": {"type": "string"},
                    "value": {"type": "string"},
                },
                "required": ["action", "target"],
            },
        },
        {
            "type": "function",
            "name": "request_scale_reference",
            "description": "Record that a physical scale reference was requested from the policyholder.",
            "parameters": {
                "type": "object",
                "properties": {"preferred_type": {"type": "string"}},
            },
        },
        {
            "type": "function",
            "name": "finalize_claim_packet",
            "description": "Price all identified items locally, compute room surface areas, audit, and export claim_packet.json + RISD HTML/PDF.",
            "parameters": {
                "type": "object",
                "properties": {"notes": {"type": "string"}},
            },
        },
    ]


async def execute_sweep_tool(
    session: SweepSession,
    name: str,
    args: dict[str, Any],
    *,
    send_fn: Callable[[dict[str, Any]], Any],
    state_fn: Callable[[SweepSession], dict[str, Any]],
    genai_client: Any = None,
) -> tuple[dict[str, Any], bool]:
    """Execute one sweep tool deterministically and notify the UI."""
    urgent = False
    if name == "capture_shelf_keyframe":
        if session.latest_frame_bytes is None or time.monotonic() - session.latest_frame_at > FRAME_MAX_AGE_SECONDS:
            return {"captured": False, "message": "No fresh camera frame available."}, False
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
            proc = await process_keyframe_incremental(session, kf, genai_client=genai_client)
            await send_fn({"type": "state", "state": state_fn(session)})
            return {"captured": True, **proc}, bool(proc.get("needs_art_confirmation"))
        return {"captured": False, "message": "Frame decode failed."}, False

    if name == "apply_voice_override":
        res = apply_voice_override_action(
            session,
            str(args.get("action") or ""),
            str(args.get("target") or ""),
            str(args.get("value") or ""),
        )
        await send_fn({"type": "state", "state": state_fn(session)})
        return res, False

    if name == "request_scale_reference":
        return {"requested": True, "preferred_type": str(args.get("preferred_type") or "credit_card")}, False

    if name == "finalize_claim_packet":
        packet = await finalize_sweep_packet(session, genai_client=genai_client)
        await send_fn({"type": "state", "state": state_fn(session)})
        await send_fn({"type": "packet_ready", "packet": packet.model_dump()})
        return {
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
        }, True

    return {"error": f"Unknown tool: {name}"}, False


async def run_openai_realtime_bridge(
    websocket: Any,
    session: SweepSession,
    *,
    send_fn: Callable[[dict[str, Any]], Any],
    append_turn_fn: Callable[[SweepSession, str, str, Optional[str]], str],
    state_fn: Callable[[SweepSession], dict[str, Any]],
) -> bool:
    """Connect to OpenAI Realtime WebSocket (`wss://api.openai.com/v1/realtime`) with audio, vision & tools.

    Returns True if session ran cleanly, False if Realtime model access failed so caller can fall back
    to turn-based Voice+Vision automatically.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return False

    model = os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime").strip()
    base_ws = os.getenv("OPENAI_REALTIME_WS_URL", "wss://api.openai.com/v1/realtime").strip()
    url = f"{base_ws}?model={model}"
    headers = {"Authorization": f"Bearer {api_key}", "OpenAI-Beta": "realtime=v1"}

    try:
        rt_ws = await websockets.connect(url, additional_headers=headers, max_size=16 * 1024 * 1024)
    except Exception as exc:
        logger.warning("OpenAI Realtime connect failed (%s); falling back to turn-based Voice+Vision.", exc)
        return False

    session.live_model = f"openai:{model}"
    tasks: set[asyncio.Task[Any]] = set()
    last_image_push_at = 0.0
    last_cv_alert_at = 0.0
    pending_agent_text = {"id": uuid.uuid4().hex, "text": ""}

    try:
        async with rt_ws:
            await rt_ws.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "session": {
                            "modalities": ["audio", "text"],
                            "instructions": f"{SYSTEM_INSTRUCTION}\nCURRENT CLAIM LOCALE: country={session.country}, currency={session.currency}.",
                            "voice": os.getenv("OPENAI_VOICE", "alloy").strip(),
                            "input_audio_format": "pcm16",
                            "output_audio_format": "pcm16",
                            "input_audio_transcription": {"model": "whisper-1"},
                            "turn_detection": {"type": "server_vad", "threshold": 0.55, "silence_duration_ms": 650},
                            "tools": _openai_realtime_tools(),
                            "tool_choice": "auto",
                        },
                    }
                )
            )
            await send_fn({"type": "session", "model": session.live_model, "live_mode": "openai_realtime", "tools": TOOL_NAMES})
            await send_fn({"type": "state", "state": state_fn(session)})
            await send_fn({"type": "ready"})

            async def _run_tool_bg(call_id: str, name: str, args: dict[str, Any]) -> None:
                started = time.monotonic()
                entry = {"id": call_id, "name": name, "args": args, "phase": "running", "headline": tool_headline(name, args, None)}
                session.tool_activity = [x for x in session.tool_activity if x["id"] != call_id] + [entry]
                await send_fn({"type": "tool", **entry})
                try:
                    res, _ = await execute_sweep_tool(session, name, args, send_fn=send_fn, state_fn=state_fn)
                    entry.update(phase="done", headline=tool_headline(name, args, res), duration_ms=int((time.monotonic() - started) * 1000), result=res)
                except Exception as exc:
                    res = {"error": str(exc)}
                    entry.update(phase="error", headline=str(exc), duration_ms=int((time.monotonic() - started) * 1000), result=res)
                session.tool_activity = [x for x in session.tool_activity if x["id"] != call_id] + [entry]
                await send_fn({"type": "tool", **entry})
                await rt_ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {"type": "function_call_output", "call_id": call_id, "output": json.dumps(res)},
                        }
                    )
                )
                await rt_ws.send(json.dumps({"type": "response.create"}))

            async def client_to_openai() -> None:
                nonlocal last_image_push_at, last_cv_alert_at
                while True:
                    raw = await websocket.receive_text()
                    if len(raw) > MAX_MESSAGE_BYTES:
                        continue
                    msg = json.loads(raw)
                    kind = msg.get("type")
                    if kind == "close":
                        return
                    if kind == "locale":
                        apply_voice_override_action(session, "set_locale", str(msg.get("country") or session.country), str(msg.get("currency") or session.currency))
                        await send_fn({"type": "state", "state": state_fn(session)})
                        await rt_ws.send(
                            json.dumps(
                                {
                                    "type": "session.update",
                                    "session": {
                                        "instructions": f"{SYSTEM_INSTRUCTION}\nCURRENT CLAIM LOCALE: country={session.country}, currency={session.currency}."
                                    },
                                }
                            )
                        )
                    elif kind == "text":
                        txt = str(msg.get("text") or "").strip()
                        if not txt:
                            continue
                        tid = str(msg.get("id") or uuid.uuid4().hex)
                        append_turn_fn(session, "Claimant", txt, tid)
                        await send_fn({"type": "transcript", "speaker": "Claimant", "text": txt, "id": tid, "final": True})
                        await rt_ws.send(
                            json.dumps(
                                {
                                    "type": "conversation.item.create",
                                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": txt}]},
                                }
                            )
                        )
                        await rt_ws.send(json.dumps({"type": "response.create"}))
                    elif kind == "audio":
                        pcm16 = base64.b64decode(msg.get("data") or "")
                        if pcm16 and len(pcm16) % 2 == 0:
                            pcm24 = _resample_pcm16_16k_to_24k(pcm16)
                            await rt_ws.send(
                                json.dumps(
                                    {
                                        "type": "input_audio_buffer.append",
                                        "audio": base64.b64encode(pcm24).decode("ascii"),
                                    }
                                )
                            )
                    elif kind in {"video", "keyframe"}:
                        b64 = msg.get("data") or ""
                        data = base64.b64decode(b64)
                        if not data.startswith(b"\xff\xd8\xff"):
                            continue
                        q_report, saved_kf = await ingest_incoming_frame(
                            session,
                            data,
                            yaw_deg=float(msg["yaw_deg"]) if msg.get("yaw_deg") is not None else None,
                            pitch_deg=float(msg["pitch_deg"]) if msg.get("pitch_deg") is not None else None,
                            high_res=(kind == "keyframe"),
                            zone_label=str(msg.get("zone_label") or "auto"),
                        )
                        now = time.monotonic()
                        if q_report is not None:
                            await send_fn({"type": "quality", "quality": q_report.model_dump()})
                        if saved_kf is not None:
                            t = asyncio.create_task(process_keyframe_incremental(session, saved_kf))
                            tasks.add(t)
                            t.add_done_callback(lambda d: tasks.discard(d))
                            t.add_done_callback(lambda _: asyncio.create_task(send_fn({"type": "state", "state": state_fn(session)})))

                        # Stream camera frames as input_image to Realtime every 2.0s or on CV quality warning
                        need_alert = q_report is not None and (q_report.is_blurry or q_report.has_glare or q_report.is_panning_fast or q_report.is_too_dark)
                        if kind == "video" and (now - last_image_push_at >= 2.0 or (need_alert and now - last_cv_alert_at >= 5.0)):
                            last_image_push_at = now
                            content = [{"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}]
                            if need_alert and now - last_cv_alert_at >= 5.0:
                                last_cv_alert_at = now
                                content.insert(0, {"type": "input_text", "text": f"CV QUALITY ALERT: {q_report.guidance_hint}"})
                            await rt_ws.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.create",
                                        "item": {"type": "message", "role": "user", "content": content},
                                    }
                                )
                            )
                            if need_alert:
                                await rt_ws.send(json.dumps({"type": "response.create"}))

            async def openai_to_client() -> None:
                nonlocal pending_agent_text
                async for raw in rt_ws:
                    ev = json.loads(raw)
                    etype = ev.get("type", "")
                    if etype == "error":
                        msg_err = (ev.get("error") or {}).get("message") or "OpenAI Realtime error"
                        await send_fn({"type": "error", "message": msg_err})
                    elif etype == "input_audio_buffer.speech_started":
                        await send_fn({"type": "interrupted"})
                    elif etype == "conversation.item.input_audio_transcription.completed":
                        utxt = str(ev.get("transcript") or "").strip()
                        if utxt:
                            tid = uuid.uuid4().hex
                            append_turn_fn(session, "Claimant", utxt, tid)
                            await send_fn({"type": "transcript", "speaker": "Claimant", "text": utxt, "id": tid, "final": True})
                    elif etype == "response.audio.delta":
                        if ev.get("delta"):
                            await send_fn({"type": "audio", "data": ev["delta"], "mime_type": "audio/pcm;rate=24000"})
                    elif etype == "response.audio_transcript.delta":
                        delta = ev.get("delta") or ""
                        if delta:
                            pending_agent_text["text"] += delta
                            await send_fn({"type": "transcript", "speaker": "Agent", **pending_agent_text, "final": False})
                    elif etype == "response.audio_transcript.done":
                        if pending_agent_text["text"].strip():
                            append_turn_fn(session, "Agent", pending_agent_text["text"], pending_agent_text["id"])
                            await send_fn({"type": "transcript", "speaker": "Agent", **pending_agent_text, "final": True})
                        pending_agent_text = {"id": uuid.uuid4().hex, "text": ""}
                    elif etype == "response.done":
                        await send_fn({"type": "turn_complete"})
                    elif etype == "response.function_call_arguments.done":
                        cid = str(ev.get("call_id") or uuid.uuid4().hex)
                        fn_name = str(ev.get("name") or "")
                        try:
                            fn_args = json.loads(ev.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            fn_args = {}
                        t = asyncio.create_task(_run_tool_bg(cid, fn_name, fn_args))
                        tasks.add(t)
                        t.add_done_callback(lambda d: tasks.discard(d))

            pair = [asyncio.create_task(client_to_openai()), asyncio.create_task(openai_to_openai_wait := openai_to_client())]
            done, pending_tasks = await asyncio.wait(pair, timeout=20 * 60, return_when=asyncio.FIRST_COMPLETED)
            for p in pending_tasks:
                p.cancel()
            for d in done:
                with contextlib.suppress(asyncio.CancelledError):
                    d.result()
        return True
    finally:
        for t in list(tasks):
            t.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)


async def run_turn_voice_vision_bridge(
    websocket: Any,
    session: SweepSession,
    *,
    send_fn: Callable[[dict[str, Any]], Any],
    append_turn_fn: Callable[[SweepSession, str, str, Optional[str]], str],
    state_fn: Callable[[SweepSession], dict[str, Any]],
) -> None:
    """Universal Voice+Vision bridge for OpenRouter, Groq, Anthropic, or non-Realtime OpenAI keys.

    Buffers mic audio with RMS energy VAD -> Whisper/browser STT -> multimodal chat+tools ->
    OpenAI TTS PCM24 or browser SpeechSynthesis fallback.
    """
    status = detect_provider_status()
    session.live_model = f"{status.provider}:{status.vision_model}"
    await send_fn(
        {
            "type": "session",
            "model": session.live_model,
            "live_mode": "turn_voice_vision",
            "stt_backend": status.stt_backend,
            "tts_backend": status.tts_backend,
            "tools": TOOL_NAMES,
        }
    )
    await send_fn({"type": "state", "state": state_fn(session)})
    await send_fn({"type": "ready"})

    speech_buf = bytearray()
    speech_active = False
    last_voice_at = 0.0
    last_cv_alert_at = 0.0
    conv_history: list[dict[str, str]] = []
    tasks: set[asyncio.Task[Any]] = set()

    async def _handle_user_utterance(user_text: str) -> None:
        txt = user_text.strip()
        if not txt:
            return
        tid = uuid.uuid4().hex
        append_turn_fn(session, "Claimant", txt, tid)
        await send_fn({"type": "transcript", "speaker": "Claimant", "text": txt, "id": tid, "final": True})
        conv_history.append({"role": "user", "content": txt})

        # Compose lightweight JSON-tool response using latest camera frame if available
        frame_b64 = ""
        if session.latest_frame_bytes and time.monotonic() - session.latest_frame_at < 15.0:
            frame_b64 = base64.b64encode(session.latest_frame_bytes).decode("ascii")

        sys_prompt = (
            f"{SYSTEM_INSTRUCTION}\nLOCALE: {session.country}/{session.currency}. "
            f"Books so far: {len(session.deduped_books)}, Items: {len(session.deduped_items)}, "
            f"Scale calibrated: {session.calibration.scale_method if session.calibration else 'none'}.\n"
            'Respond ONLY as valid JSON: {"spoken_reply": "short 1-2 sentence reply", '
            '"tool_calls": [{"name": "capture_shelf_keyframe|apply_voice_override|finalize_claim_packet", "args": {...}}]}.'
        )
        history_txt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in conv_history[-8:])
        prompt = f"{sys_prompt}\n\nRECENT DIALOGUE:\n{history_txt}"

        reply_text = "Got it — continuing the sweep."
        tool_calls: list[dict[str, Any]] = []
        try:
            if status.provider == "ollama":
                ollama_schema = {
                    "type": "object",
                    "properties": {
                        "spoken_reply": {"type": "string"},
                        "tool_calls": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "args": {"type": "object"},
                                },
                                "required": ["name", "args"],
                            },
                        },
                    },
                    "required": ["spoken_reply", "tool_calls"],
                }
                raw = await ollama_chat_json(
                    prompt,
                    model=status.vision_model,
                    schema_dict=ollama_schema,
                    image_b64=frame_b64,
                    temperature=0.2,
                    timeout_s=45.0,
                )
            elif status.provider in _OPENAI_STYLE_PROVIDERS:
                client = _openai_client(status.provider)
                content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                if frame_b64:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}})
                kwargs: dict[str, Any] = {"model": status.vision_model, "messages": [{"role": "user", "content": content}], "temperature": 0.2}
                if status.provider in {"openai", "groq", "ollama", "together", "mistral"}:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = await client.chat.completions.create(**kwargs)
                raw = resp.choices[0].message.content or "{}"
            elif status.provider == "anthropic":
                import httpx

                content_a: list[dict[str, Any]] = []
                if frame_b64:
                    content_a.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": frame_b64}})
                content_a.append({"type": "text", "text": prompt})
                async with httpx.AsyncClient(timeout=25.0) as http:
                    r = await http.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={"x-api-key": os.getenv("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01", "content-type": "application/json"},
                        json={"model": status.vision_model, "max_tokens": 600, "temperature": 0.2, "messages": [{"role": "user", "content": content_a}]},
                    )
                    r.raise_for_status()
                    raw = "".join(p.get("text", "") for p in r.json().get("content", []) if p.get("type") == "text")
            else:
                raw = "{}"

            m_json = raw[raw.find("{") : raw.rfind("}") + 1] if "{" in raw else "{}"
            parsed = json.loads(m_json)
            reply_text = str(parsed.get("spoken_reply") or reply_text).strip()
            tool_calls = list(parsed.get("tool_calls") or [])
        except Exception as exc:
            logger.warning("Turn voice+vision error: %s", exc)
            reply_text = "I noted that; please continue panning slowly."

        for tc in tool_calls:
            fn = str(tc.get("name") or "")
            args = dict(tc.get("args") or {})
            cid = uuid.uuid4().hex
            entry = {"id": cid, "name": fn, "args": args, "phase": "running", "headline": tool_headline(fn, args, None)}
            await send_fn({"type": "tool", **entry})
            res, _ = await execute_sweep_tool(session, fn, args, send_fn=send_fn, state_fn=state_fn)
            entry.update(phase="done", headline=tool_headline(fn, args, res), result=res)
            await send_fn({"type": "tool", **entry})

        conv_history.append({"role": "assistant", "content": reply_text})
        aid = uuid.uuid4().hex
        append_turn_fn(session, "Agent", reply_text, aid)
        await send_fn({"type": "transcript", "speaker": "Agent", "text": reply_text, "id": aid, "final": True})

        pcm24 = await synthesize_pcm24_speech(reply_text)
        if pcm24:
            await send_fn({"type": "audio", "data": base64.b64encode(pcm24).decode("ascii"), "mime_type": "audio/pcm;rate=24000"})
        else:
            await send_fn({"type": "speak", "text": reply_text})
        await send_fn({"type": "turn_complete"})

    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw) > MAX_MESSAGE_BYTES:
                continue
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "close":
                return
            if kind == "locale":
                apply_voice_override_action(session, "set_locale", str(msg.get("country") or session.country), str(msg.get("currency") or session.currency))
                await send_fn({"type": "state", "state": state_fn(session)})
            elif kind == "text":
                await send_fn({"type": "interrupted"})
                await _handle_user_utterance(str(msg.get("text") or ""))
            elif kind == "audio":
                chunk = base64.b64decode(msg.get("data") or "")
                if not chunk or len(chunk) % 2 != 0:
                    continue
                samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
                now = time.monotonic()
                if rms > 550.0:
                    if not speech_active:
                        await send_fn({"type": "interrupted"})
                    speech_active = True
                    last_voice_at = now
                    speech_buf.extend(chunk)
                elif speech_active:
                    speech_buf.extend(chunk)
                    if now - last_voice_at >= 0.95 or len(speech_buf) > 16000 * 2 * 12:
                        audio_bytes = bytes(speech_buf)
                        speech_buf.clear()
                        speech_active = False
                        if len(audio_bytes) >= 16000:  # >= 0.5s audio
                            txt = await transcribe_pcm16_audio(audio_bytes, 16000)
                            if txt:
                                await _handle_user_utterance(txt)
            elif kind in {"video", "keyframe"}:
                b64 = msg.get("data") or ""
                data = base64.b64decode(b64)
                if not data.startswith(b"\xff\xd8\xff"):
                    continue
                q_report, saved_kf = await ingest_incoming_frame(
                    session,
                    data,
                    yaw_deg=float(msg["yaw_deg"]) if msg.get("yaw_deg") is not None else None,
                    pitch_deg=float(msg["pitch_deg"]) if msg.get("pitch_deg") is not None else None,
                    high_res=(kind == "keyframe"),
                    zone_label=str(msg.get("zone_label") or "auto"),
                )
                now = time.monotonic()
                if q_report is not None:
                    await send_fn({"type": "quality", "quality": q_report.model_dump()})
                    if (q_report.is_blurry or q_report.has_glare or q_report.is_panning_fast or q_report.is_too_dark) and (now - last_cv_alert_at >= 6.0):
                        last_cv_alert_at = now
                        await send_fn({"type": "speak", "text": q_report.guidance_hint})
                if saved_kf is not None:
                    t = asyncio.create_task(process_keyframe_incremental(session, saved_kf))
                    tasks.add(t)
                    t.add_done_callback(lambda d: tasks.discard(d))
                    t.add_done_callback(lambda _: asyncio.create_task(send_fn({"type": "state", "state": state_fn(session)})))
    finally:
        for t in list(tasks):
            t.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)
