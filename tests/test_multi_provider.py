"""Tests for multi-provider LLM, Vision, Grounded Search, PCM resampling, and /api/health reporting."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient

from app.live_transports import _resample_pcm16_16k_to_24k
from app.llm_provider import detect_provider_status, grounded_web_search_json, structured_vision_call
from app.server import app
from pydantic import BaseModel


class _SimpleSchema(BaseModel):
    title: str
    confidence: float


def test_provider_auto_detection_precedence():
    clean = {k: "" for k in ["LLM_PROVIDER", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY"]}
    with patch.dict(os.environ, clean, clear=False):
        assert detect_provider_status().provider == "none"

    with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "sk-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "openai"
        assert st.live_mode == "openai_realtime"
        assert st.search_backend == "openai_web_search"

    with patch.dict(os.environ, {**clean, "OPENROUTER_API_KEY": "sk-or-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "openrouter"
        assert st.live_mode == "turn_voice_vision"
        assert st.search_backend == "openrouter_web"

    with patch.dict(os.environ, {**clean, "GROQ_API_KEY": "gsk-test", "TAVILY_API_KEY": "tvly-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "groq"
        assert st.stt_backend == "groq_whisper"
        assert st.search_backend == "tavily"

    with patch.dict(os.environ, {**clean, "ANTHROPIC_API_KEY": "sk-ant-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "anthropic"
        assert st.live_mode == "turn_voice_vision"


def test_openai_structured_vision_and_web_search_citations():
    clean = {k: "" for k in ["LLM_PROVIDER", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY"]}
    fake_chat_resp = NS(choices=[NS(message=NS(content='{"title": "Dune", "confidence": 0.91}'))])
    fake_web_resp = NS(
        output_text='{"new_price_amount": 18.5, "new_price_currency": "USD"}',
        output=[
            NS(
                type="message",
                content=[
                    NS(
                        annotations=[
                            NS(type="url_citation", url="https://bookshop.org/dune", title="Bookshop.org")
                        ]
                    )
                ],
            )
        ],
    )
    fake_client = NS(
        chat=NS(completions=NS(create=AsyncMock(return_value=fake_chat_resp))),
        responses=NS(create=AsyncMock(return_value=fake_web_resp)),
    )

    with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "sk-test"}, clear=False), \
         patch("app.llm_provider._openai_client", return_value=fake_client):
        parsed = asyncio.run(structured_vision_call(b"\xff\xd8\xff", "Read spine", _SimpleSchema))
        assert parsed is not None
        assert parsed.title == "Dune"

        data, chunks = asyncio.run(grounded_web_search_json("Find price"))
        assert data["new_price_amount"] == 18.5
        assert chunks == [{"title": "Bookshop.org", "url": "https://bookshop.org/dune"}]


def test_openai_web_search_rejects_empty_citations():
    clean = {k: "" for k in ["LLM_PROVIDER", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY", "SERPER_API_KEY"]}
    fake_empty_web = NS(output_text='{"new_price_amount": 99.0}', output=[])
    fake_client = NS(responses=NS(create=AsyncMock(return_value=fake_empty_web)))

    with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "sk-test"}, clear=False), \
         patch("app.llm_provider._openai_client", return_value=fake_client):
        data, chunks = asyncio.run(grounded_web_search_json("Find price"))
        assert data == {}
        assert chunks == []


def test_pcm_16k_to_24k_resampling():
    in_pcm = (np.arange(1600, dtype=np.int16)).tobytes()  # 100ms @ 16kHz
    out_pcm = _resample_pcm16_16k_to_24k(in_pcm)
    out_samples = np.frombuffer(out_pcm, dtype=np.int16)
    assert len(out_samples) == 2400  # 100ms @ 24kHz


def test_health_reports_configured_provider():
    clean = {k: "" for k in ["LLM_PROVIDER", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"]}
    with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "sk-test"}, clear=False):
        with TestClient(app, base_url="http://127.0.0.1:4177") as c:
            h = c.get("/api/health").json()
            assert h["provider"] == "openai"
            assert h["live_mode"] == "openai_realtime"
            assert h["search_backend"] == "openai_web_search"
