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
from app.llm_provider import (
    _search_web_open_backends,
    check_ollama_health,
    detect_provider_status,
    grounded_web_search_json,
    structured_vision_call,
)
from app.server import app
from pydantic import BaseModel


class _SimpleSchema(BaseModel):
    title: str
    confidence: float


_ALL_ENV_KEYS = [
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "ANTHROPIC_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
    "TOGETHER_API_KEY",
    "MISTRAL_API_KEY",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "CUSTOM_BASE_URL",
    "TAVILY_API_KEY",
    "SERPER_API_KEY",
    "SEARXNG_URL",
]


def test_provider_auto_detection_precedence():
    clean = {k: "" for k in _ALL_ENV_KEYS}
    with patch.dict(os.environ, clean, clear=False):
        assert detect_provider_status().provider == "none"

    with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "sk-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "openai"
        assert st.live_mode == "openai_realtime"
        assert st.search_backend == "openai_web_search"

    with patch.dict(os.environ, {**clean, "HF_TOKEN": "hf_test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "huggingface"
        assert st.vision_model == "Qwen/Qwen2.5-VL-7B-Instruct"
        assert st.search_backend == "duckduckgo"
        assert st.stt_backend == "browser"

    with patch.dict(os.environ, {**clean, "OLLAMA_MODEL": "qwen2.5vl:7b", "SEARXNG_URL": "http://localhost:8080"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "ollama"
        assert st.search_backend == "searxng"
        assert st.stt_backend == "browser"

    with patch.dict(os.environ, {**clean, "TOGETHER_API_KEY": "tog-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "together"
        assert st.search_backend == "duckduckgo"

    with patch.dict(os.environ, {**clean, "MISTRAL_API_KEY": "mis-test"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "mistral"
        assert st.vision_model == "pixtral-12b-2409"

    with patch.dict(os.environ, {**clean, "CUSTOM_BASE_URL": "http://localhost:8000/v1"}, clear=False):
        st = detect_provider_status()
        assert st.provider == "custom"
        assert st.search_backend == "duckduckgo"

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


def test_duckduckgo_html_parser_filters_ads_and_extracts_organic_results():
    sample_html = """
    <html><body>
      <div class="result"><a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=foo">Ad</a><a class="result__snippet">$9.99</a></div>
      <div class="result"><a class="result__a" href="https://www.thriftbooks.com/w/dune/248441/">Dune by Frank Herbert</a><a class="result__snippet">Buy Dune used for $7.79</a></div>
    </body></html>
    """
    fake_resp = NS(status_code=200, text=sample_html)

    class _FakeHTTP:
        async def __aenter__(self):
            return NS(post=AsyncMock(return_value=fake_resp))

        async def __aexit__(self, *args):
            return False

    with patch("app.llm_provider.httpx.AsyncClient", return_value=_FakeHTTP()):
        hits = asyncio.run(_search_web_open_backends("duckduckgo", "Dune price"))
    assert len(hits) == 1
    assert hits[0]["url"] == "https://www.thriftbooks.com/w/dune/248441/"
    assert "$7.79" in hits[0]["snippet"]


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
    clean = {k: "" for k in _ALL_ENV_KEYS}
    with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "sk-test"}, clear=False):
        with TestClient(app, base_url="http://127.0.0.1:4177") as c:
            h = c.get("/api/health").json()
            assert h["provider"] == "openai"
            assert h["live_mode"] == "openai_realtime"
            assert h["search_backend"] == "openai_web_search"


def test_ollama_native_structured_vision_and_health():
    clean = {k: "" for k in _ALL_ENV_KEYS}
    captured = {}

    class _FakeOllamaHTTP:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            captured["url"] = url
            captured["json"] = json
            return NS(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {"message": {"content": '{"title": "Interaction of Color", "confidence": 0.93}'}},
            )

        async def get(self, url):
            return NS(
                status_code=200,
                json=lambda: {"models": [{"name": "qwen2.5vl:7b"}]},
            )

    with patch.dict(os.environ, {**clean, "LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "qwen2.5vl:7b"}, clear=False), \
         patch("app.llm_provider.httpx.AsyncClient", return_value=_FakeOllamaHTTP()):
        parsed = asyncio.run(structured_vision_call(b"\xff\xd8\xff", "Read spine", _SimpleSchema))
        assert parsed is not None
        assert parsed.title == "Interaction of Color"
        assert captured["url"].endswith("/api/chat")
        assert isinstance(captured["json"]["format"], dict)
        assert len(captured["json"]["messages"][0]["images"]) == 1

        health_info = asyncio.run(check_ollama_health("qwen2.5vl:7b"))
        assert health_info["reachable"] is True
        assert health_info["model_pulled"] is True
