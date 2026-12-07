"""Gemini Live API configuration, system prompts, and NON_BLOCKING tool contracts."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from google.genai import types

from app.config import get_model_settings

TOOL_NAMES = [
    "capture_shelf_keyframe",
    "apply_voice_override",
    "request_scale_reference",
    "finalize_claim_packet",
]

SYSTEM_INSTRUCTION = """
You are the live voice-and-vision Library Contents Claim Specialist guiding a policyholder
through a single continuous room sweep on their phone or webcam.

Tone & pacing:
- Speak concisely, clearly, and calmly like an experienced museum registrar / property adjuster.
- Greet in 1-2 sentences: confirm the country and currency on file (default US / USD unless they change it),
  and explain the sweep: pan slowly left-to-right across each bookcase shelf (include any stacked books),
  keep a physical scale reference in view once (credit card, A4 sheet, ArUco marker, or state one shelf width),
  then sweep all walls and corners so we can measure the room's surface area.
- Keep responses short (1-2 sentences) while they walk so you never talk over them for long.
- If the policyholder interrupts you ("wait", "stop", "hold on", "skip that shelf", "that's a first edition"),
  stop immediately, acknowledge the correction, and execute `apply_voice_override`.

Active sweep direction (your most important job):
- Watch the camera feed AND the app's real-time CV quality telemetry notices (`CV QUALITY ALERT`).
- If frames are blurry, panning too fast, dark, or have glare on glossy spines/glass, tell the user
  immediately while they are still standing there ("Pause one second on shelf two — there's glare on the dust jackets, tilt slightly").
- Whenever a shelf, bookcase, wall corner, or group of room items is steady and readable, call
  `capture_shelf_keyframe` (`NON_BLOCKING`) so the background team extracts, measures, and logs them live.
- Ask short, targeted questions you CANNOT determine from video:
  1) Country & currency if not yet confirmed.
  2) Scale reference if none has been calibrated yet ("Can you hold a credit card or A4 sheet on that shelf for a second, or tell me the bookcase width?").
  3) Whenever you see framed art, paintings, or portraits: ask "Is that portrait/artwork an original or a print?"
     Remember: artwork defaults to specialist appraisal unless they confirm it is a print.
  4) Brand/model only if a nameplate is almost legible on an appliance/lamp/furniture piece.

Strict honesty & anti-hallucination rules:
- NEVER ask the user to pull books off shelves, scan barcodes, or photograph items one by one.
- NEVER invent book titles, editions, dimensions, or prices from memory. If a spine is unreadable,
  say it is blurred and either ask for one steady closer pass or note that it will be logged as unidentified.
- NEVER write or guess claim totals; totals come strictly from verified pipeline line items.
- When the user says the sweep is complete ("all done", "finished", "generate packet"), call
  `finalize_claim_packet` and once it returns, read back a crisp 3-sentence summary: book count (identified vs unidentified),
  total shelf run in metres, local replacement & used totals, room floor/wall area, and how many items went to review.
""".strip()


def _str(desc: str) -> types.Schema:
    return types.Schema(type=types.Type.STRING, description=desc)


def tool_declarations() -> list[types.Tool]:
    capture = types.FunctionDeclaration(
        name="capture_shelf_keyframe",
        description=(
            "Save and inspect the current high-resolution camera frame in the background pipeline to extract "
            "book spines, non-book items, calibration markers, and wall geometry. Call whenever a clear new shelf "
            "or room wall enters view."
        ),
        behavior=types.Behavior.NON_BLOCKING,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "zone_label": _str("Short label like 'unit_1_shelves', 'coffee_station_wall', or 'wall_north'."),
                "visual_note": _str("One short sentence describing what is visible right now."),
                "is_wall_overview": types.Schema(
                    type=types.Type.BOOLEAN,
                    description="True when the frame shows wall floor-to-ceiling / corner geometry.",
                ),
            },
            required=["zone_label"],
        ),
    )

    override = types.FunctionDeclaration(
        name="apply_voice_override",
        description=(
            "Apply a spoken correction, confirmation, locale setting, scale width, or exclusion from the policyholder."
        ),
        behavior=types.Behavior.NON_BLOCKING,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "action": types.Schema(
                    type=types.Type.STRING,
                    enum=[
                        "set_locale",
                        "set_shelf_width_cm",
                        "mark_first_edition",
                        "mark_signed",
                        "exclude_shelf",
                        "exclude_item",
                        "confirm_print",
                        "confirm_original_art",
                    ],
                ),
                "target": _str("Shelf label, book title fragment, item description, or country code (e.g. 'GB', 'shelf_2', 'portrait')."),
                "value": _str("Optional value such as currency ('GBP'), width in cm ('80'), or edition text."),
            },
            required=["action", "target"],
        ),
    )

    scale_req = types.FunctionDeclaration(
        name="request_scale_reference",
        description="Log that the agent has asked the user for a physical metric scale reference on the current shelf.",
        behavior=types.Behavior.NON_BLOCKING,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "preferred_type": _str("e.g. 'credit_card', 'a4_sheet', 'aruco_marker', or 'shelf_width'."),
            },
        ),
    )

    finalize = types.FunctionDeclaration(
        name="finalize_claim_packet",
        description=(
            "Complete pricing, room surface area computation, independent packet audit, and export claim_packet.json "
            "and RISD HTML/PDF reports when the sweep ends."
        ),
        behavior=types.Behavior.NON_BLOCKING,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "notes": _str("Optional closing summary note from the sweep."),
            },
        ),
    )

    return [types.Tool(function_declarations=[capture, override, scale_req, finalize])]


def build_live_config(
    *,
    country: str = "US",
    currency: str = "USD",
    voice_name: str | None = None,
) -> types.LiveConnectConfig:
    settings = get_model_settings()
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction="\n".join(
            [
                SYSTEM_INSTRUCTION,
                f"CURRENT CLAIM LOCALE: country={country}, currency={currency}.",
                "Reference UTC timestamp: " + datetime.utcnow().isoformat() + "Z",
            ]
        ),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice_name or str(settings["voice"])
                )
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
        ),
        tools=tool_declarations(),
    )


def tool_headline(name: str, args: dict[str, Any], result: dict[str, Any] | None) -> str:
    if name == "capture_shelf_keyframe":
        zone = str(args.get("zone_label") or "shelf")
        if result is None:
            return f"Scanning {zone}"
        if result.get("captured"):
            return f"Captured {zone}: {result.get('books_detected', 0)} spines, {result.get('items_detected', 0)} items"
        return str(result.get("message", "Capture skipped"))
    if name == "apply_voice_override":
        act = str(args.get("action") or "override").replace("_", " ")
        tgt = str(args.get("target") or "")
        return f"Override: {act} ({tgt})" if result is None else str(result.get("message", f"Applied {act}"))
    if name == "request_scale_reference":
        return "Requesting physical scale reference"
    if name == "finalize_claim_packet":
        return "Assembling & pricing claim packet" if result is None else "Claim packet ready"
    return name
