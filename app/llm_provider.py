"""Unified multi-provider LLM, Vision, Web-Search Grounding, STT, and TTS abstraction.

Supports commercial AND open-source / local / zero-expiry providers via `.env` (`LLM_PROVIDER=auto|...`):
- Open-Source / Local / Persistent:
  - Ollama (`LLM_PROVIDER=ollama` or `OLLAMA_MODEL` / `OLLAMA_BASE_URL`): 100% local, zero API key (`qwen2.5vl:7b`, `llama3.2-vision`, `gemma3:12b`)
  - Hugging Face Router (`HF_TOKEN` / `HUGGINGFACE_API_KEY`): open-weight `Qwen/Qwen2.5-VL-7B-Instruct` via `router.huggingface.co/v1`
  - Together AI (`TOGETHER_API_KEY`): open-weight `Qwen/Qwen2.5-VL-72B-Instruct` / Llama-4 Vision
  - Mistral (`MISTRAL_API_KEY`): open-weight `pixtral-12b-2409`
  - Custom OpenAI-Compatible (`CUSTOM_BASE_URL`, `CUSTOM_API_KEY`, `CUSTOM_VISION_MODEL`): vLLM, LM Studio, llama.cpp, DeepSeek, etc.
- Commercial:
  - OpenAI (`OPENAI_API_KEY`), OpenRouter (`OPENROUTER_API_KEY`), Groq (`GROQ_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), Google Gemini (`GOOGLE_API_KEY`)
- Open-Source & Keyless Search Backends for Grounded Pricing:
  - Self-hosted SearXNG (`SEARXNG_URL`), keyless DuckDuckGo HTML snippets (`duckduckgo`), plus Tavily/Serper/OpenAI/Gemini/OpenRouter.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import wave
from dataclasses import dataclass
from typing import Any, Optional, Type, TypeVar

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_OPENAI_COMPAT_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "huggingface": "https://router.huggingface.co/v1",
    "together": "https://api.together.xyz/v1",
    "mistral": "https://api.mistral.ai/v1",
}


@dataclass(frozen=True)
class ProviderStatus:
    provider: str
    has_key: bool
    live_mode: str  # "gemini_live" | "openai_realtime" | "turn_voice_vision" | "none"
    vision_model: str
    search_backend: str
    realtime_model: str = ""
    tts_backend: str = "browser"
    stt_backend: str = "browser"


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def _pick_search_backend(default_backend: str) -> str:
    if _env("TAVILY_API_KEY"):
        return "tavily"
    if _env("SERPER_API_KEY"):
        return "serper"
    if _env("SEARXNG_URL"):
        return "searxng"
    return default_backend


def detect_provider_status() -> ProviderStatus:
    """Resolve active LLM/vision/voice/search provider from environment variables."""
    pref = (_env("LLM_PROVIDER") or "auto").lower()

    has_openai = bool(_env("OPENAI_API_KEY"))
    has_gemini = bool(_env("GOOGLE_API_KEY") or _env("GEMINI_API_KEY"))
    has_openrouter = bool(_env("OPENROUTER_API_KEY"))
    has_groq = bool(_env("GROQ_API_KEY"))
    has_anthropic = bool(_env("ANTHROPIC_API_KEY"))
    has_hf = bool(_env("HF_TOKEN") or _env("HUGGINGFACE_API_KEY"))
    has_together = bool(_env("TOGETHER_API_KEY"))
    has_mistral = bool(_env("MISTRAL_API_KEY"))
    has_ollama = bool(_env("OLLAMA_MODEL") or _env("OLLAMA_BASE_URL") or pref == "ollama")
    has_custom = bool(_env("CUSTOM_BASE_URL"))

    chosen = "none"
    if pref != "auto":
        chosen = pref
    elif has_openai:
        chosen = "openai"
    elif has_gemini:
        chosen = "gemini"
    elif has_hf:
        chosen = "huggingface"
    elif has_openrouter:
        chosen = "openrouter"
    elif has_groq:
        chosen = "groq"
    elif has_together:
        chosen = "together"
    elif has_mistral:
        chosen = "mistral"
    elif has_anthropic:
        chosen = "anthropic"
    elif has_ollama:
        chosen = "ollama"
    elif has_custom:
        chosen = "custom"

    default_stt = "groq_whisper" if has_groq else ("openai_whisper" if has_openai else "browser")
    default_tts = "openai_tts" if has_openai else "browser"

    if chosen == "openai" and has_openai:
        use_rt = (_env("OPENAI_USE_REALTIME") or "true").lower() == "true"
        return ProviderStatus(
            provider="openai",
            has_key=True,
            live_mode="openai_realtime" if use_rt else "turn_voice_vision",
            vision_model=_env("OPENAI_VISION_MODEL") or "gpt-4.1-mini",
            search_backend=_pick_search_backend("openai_web_search"),
            realtime_model=_env("OPENAI_REALTIME_MODEL") or "gpt-realtime",
            tts_backend="openai_tts",
            stt_backend="openai_whisper",
        )
    if chosen == "gemini" and has_gemini:
        return ProviderStatus(
            provider="gemini",
            has_key=True,
            live_mode="gemini_live",
            vision_model=_env("LIBRARY_VISION_MODEL") or "gemini-3.8-flash",
            search_backend=_pick_search_backend("gemini_google_search"),
            realtime_model=_env("LIBRARY_LIVE_MODEL") or "gemini-3.8-live",
            tts_backend="gemini_live",
            stt_backend="gemini_live",
        )
    if chosen == "huggingface" and has_hf:
        return ProviderStatus(
            provider="huggingface",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("HF_VISION_MODEL") or "Qwen/Qwen2.5-VL-7B-Instruct",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )
    if chosen == "ollama" and has_ollama:
        return ProviderStatus(
            provider="ollama",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("OLLAMA_MODEL") or "qwen2.5vl:7b",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )
    if chosen == "together" and has_together:
        return ProviderStatus(
            provider="together",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("TOGETHER_VISION_MODEL") or "Qwen/Qwen2.5-VL-72B-Instruct",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )
    if chosen == "mistral" and has_mistral:
        return ProviderStatus(
            provider="mistral",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("MISTRAL_VISION_MODEL") or "pixtral-12b-2409",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )
    if chosen == "openrouter" and has_openrouter:
        return ProviderStatus(
            provider="openrouter",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("OPENROUTER_VISION_MODEL") or "openai/gpt-4o-mini",
            search_backend=_pick_search_backend("openrouter_web"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )
    if chosen == "groq" and has_groq:
        return ProviderStatus(
            provider="groq",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("GROQ_VISION_MODEL") or "meta-llama/llama-4-scout-17b-16e-instruct",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend="groq_whisper",
        )
    if chosen == "anthropic" and has_anthropic:
        return ProviderStatus(
            provider="anthropic",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("ANTHROPIC_VISION_MODEL") or "claude-sonnet-4-5",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )
    if chosen == "custom" and has_custom:
        return ProviderStatus(
            provider="custom",
            has_key=True,
            live_mode="turn_voice_vision",
            vision_model=_env("CUSTOM_VISION_MODEL") or "qwen2.5vl:7b",
            search_backend=_pick_search_backend("duckduckgo"),
            tts_backend=default_tts,
            stt_backend=default_stt,
        )

    return ProviderStatus(
        provider="none",
        has_key=False,
        live_mode="none",
        vision_model="",
        search_backend=_pick_search_backend("none"),
    )


def _strip_json_fences(raw: str) -> str:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    return m.group(0) if m else txt


def _ollama_root_url() -> str:
    raw = _env("OLLAMA_BASE_URL") or "http://localhost:11434"
    root = raw.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


async def check_ollama_health(model: str | None = None) -> dict[str, Any]:
    """Check whether local Ollama daemon is reachable and whether the configured model is pulled."""
    root = _ollama_root_url()
    target = model or _env("OLLAMA_MODEL") or "qwen2.5vl:7b"
    try:
        async with httpx.AsyncClient(timeout=1.5) as http:
            r = await http.get(f"{root}/api/tags")
            if r.status_code != 200:
                return {"reachable": False, "model_pulled": False, "target_model": target, "available_models": []}
            models = [str(m.get("name") or "") for m in r.json().get("models", [])]
            pulled = any(m == target or m.startswith(f"{target}:") or target.split(":")[0] == m.split(":")[0] for m in models)
            return {"reachable": True, "model_pulled": pulled, "target_model": target, "available_models": models}
    except Exception:
        return {"reachable": False, "model_pulled": False, "target_model": target, "available_models": []}


async def ollama_chat_json(
    prompt: str,
    *,
    model: str,
    schema_dict: Optional[dict[str, Any]] = None,
    image_b64: str = "",
    temperature: float = 0.1,
    timeout_s: float = 60.0,
) -> str:
    """Call Ollama's native `/api/chat` endpoint with grammar-constrained JSON schema & optional base64 image."""
    root = _ollama_root_url()
    msg: dict[str, Any] = {"role": "user", "content": prompt}
    if image_b64:
        msg["images"] = [image_b64]
    payload: dict[str, Any] = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": {"temperature": temperature},
    }
    if schema_dict is not None:
        payload["format"] = schema_dict
    else:
        payload["format"] = "json"

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=3.0)) as http:
        r = await http.post(f"{root}/api/chat", json=payload)
        r.raise_for_status()
        return str((r.json().get("message") or {}).get("content") or "{}")


def _openai_client(provider: str = "openai"):
    from openai import AsyncOpenAI

    if provider == "ollama":
        return AsyncOpenAI(api_key=_env("OLLAMA_API_KEY") or "ollama", base_url=f"{_ollama_root_url()}/v1")
    if provider == "huggingface":
        return AsyncOpenAI(
            api_key=_env("HF_TOKEN") or _env("HUGGINGFACE_API_KEY"),
            base_url=_OPENAI_COMPAT_BASE_URLS["huggingface"],
        )
    if provider == "together":
        return AsyncOpenAI(api_key=_env("TOGETHER_API_KEY"), base_url=_OPENAI_COMPAT_BASE_URLS["together"])
    if provider == "mistral":
        return AsyncOpenAI(api_key=_env("MISTRAL_API_KEY"), base_url=_OPENAI_COMPAT_BASE_URLS["mistral"])
    if provider == "openrouter":
        return AsyncOpenAI(api_key=_env("OPENROUTER_API_KEY"), base_url=_OPENAI_COMPAT_BASE_URLS["openrouter"])
    if provider == "groq":
        return AsyncOpenAI(api_key=_env("GROQ_API_KEY"), base_url=_OPENAI_COMPAT_BASE_URLS["groq"])
    if provider == "custom":
        return AsyncOpenAI(api_key=_env("CUSTOM_API_KEY") or "local", base_url=_env("CUSTOM_BASE_URL"))
    return AsyncOpenAI(api_key=_env("OPENAI_API_KEY"), base_url=_env("OPENAI_BASE_URL") or None)


def _gemini_client():
    if _env("GEMINI_API_KEY") and not _env("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = _env("GEMINI_API_KEY")
    from google import genai

    return genai.Client()


def has_any_vision_or_live_client(injected_client: Any = None) -> bool:
    if injected_client is not None:
        return True
    return detect_provider_status().has_key


_OPENAI_STYLE_PROVIDERS = {"openai", "openrouter", "groq", "huggingface", "together", "mistral", "ollama", "custom"}


async def structured_vision_call(
    image_bytes: bytes,
    prompt: str,
    schema_cls: Type[T],
    *,
    injected_client: Any = None,
    timeout_s: float = 45.0,
) -> Optional[T]:
    """Execute a structured vision extraction call using injected test client OR configured provider."""
    if injected_client is not None and hasattr(injected_client, "aio") and hasattr(injected_client.aio, "models"):
        from google.genai import types

        resp = await asyncio.wait_for(
            injected_client.aio.models.generate_content(
                model=_env("LIBRARY_VISION_MODEL") or "gemini-3.8-flash",
                contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"), types.Part(text=prompt)],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.1,
                ),
            ),
            timeout_s,
        )
        return schema_cls.model_validate_json(resp.text)

    status = detect_provider_status()
    if not status.has_key:
        return None

    b64 = base64.b64encode(image_bytes).decode("ascii")

    if status.provider == "gemini":
        from google.genai import types

        client = injected_client if injected_client is not None else _gemini_client()
        resp = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=status.vision_model,
                contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"), types.Part(text=prompt)],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.1,
                ),
            ),
            timeout_s,
        )
        return schema_cls.model_validate_json(resp.text)

    if status.provider == "ollama":
        raw = await ollama_chat_json(
            prompt,
            model=status.vision_model,
            schema_dict=schema_cls.model_json_schema(),
            image_b64=b64,
            temperature=0.1,
            timeout_s=timeout_s,
        )
        return schema_cls.model_validate_json(_strip_json_fences(raw))

    if status.provider in _OPENAI_STYLE_PROVIDERS:
        client = _openai_client(status.provider)
        schema_json = json.dumps(schema_cls.model_json_schema())
        full_prompt = f"{prompt}\n\nReturn ONLY valid JSON matching this JSON Schema (no markdown):\n{schema_json}"
        kwargs: dict[str, Any] = {
            "model": status.vision_model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": full_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
                    ],
                }
            ],
        }
        if status.provider in {"openai", "groq", "ollama", "together", "mistral"}:
            kwargs["response_format"] = {"type": "json_object"}
        resp = await asyncio.wait_for(client.chat.completions.create(**kwargs), timeout_s)
        raw = resp.choices[0].message.content or "{}"
        return schema_cls.model_validate_json(_strip_json_fences(raw))

    if status.provider == "anthropic":
        schema_json = json.dumps(schema_cls.model_json_schema())
        async with httpx.AsyncClient(timeout=timeout_s) as http:
            r = await http.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": _env("ANTHROPIC_API_KEY"),
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": status.vision_model,
                    "max_tokens": 2048,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                                {"type": "text", "text": f"{prompt}\n\nReturn ONLY valid JSON matching schema:\n{schema_json}"},
                            ],
                        }
                    ],
                },
            )
            r.raise_for_status()
            parts = r.json().get("content", [])
            txt = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
            return schema_cls.model_validate_json(_strip_json_fences(txt))

    return None


async def _search_web_open_backends(backend: str, query: str) -> list[dict[str, str]]:
    """Retrieve live web search snippets & URLs from Tavily, Serper, self-hosted SearXNG, or keyless DuckDuckGo."""
    if backend == "tavily" and _env("TAVILY_API_KEY"):
        async with httpx.AsyncClient(timeout=12.0) as http:
            r = await http.post(
                "https://api.tavily.com/search",
                json={"api_key": _env("TAVILY_API_KEY"), "query": query, "max_results": 6, "search_depth": "basic"},
            )
            if r.status_code == 200:
                return [
                    {"title": str(x.get("title") or ""), "url": str(x.get("url") or ""), "snippet": str(x.get("content") or "")}
                    for x in r.json().get("results", [])
                    if x.get("url")
                ]
    if backend == "serper" and _env("SERPER_API_KEY"):
        async with httpx.AsyncClient(timeout=12.0) as http:
            r = await http.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": _env("SERPER_API_KEY"), "Content-Type": "application/json"},
                json={"q": query, "num": 6},
            )
            if r.status_code == 200:
                return [
                    {"title": str(x.get("title") or ""), "url": str(x.get("link") or ""), "snippet": str(x.get("snippet") or "")}
                    for x in r.json().get("organic", [])
                    if x.get("link")
                ]
    if backend == "searxng" and _env("SEARXNG_URL"):
        base = _env("SEARXNG_URL").rstrip("/")
        async with httpx.AsyncClient(timeout=12.0) as http:
            r = await http.get(f"{base}/search", params={"q": query, "format": "json"})
            if r.status_code == 200:
                return [
                    {"title": str(x.get("title") or ""), "url": str(x.get("url") or ""), "snippet": str(x.get("content") or "")}
                    for x in r.json().get("results", [])[:6]
                    if x.get("url")
                ]
    if backend == "duckduckgo":
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as http:
            r = await http.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "html.parser")
                hits: list[dict[str, str]] = []
                for res in soup.select("div.result")[:8]:
                    a = res.select_one("a.result__a")
                    sn = res.select_one(".result__snippet")
                    if not a:
                        continue
                    href = str(a.get("href") or "")
                    if not href.startswith("http") or "duckduckgo.com/y.js" in href:
                        continue
                    hits.append(
                        {
                            "title": a.get_text(" ", strip=True),
                            "url": href,
                            "snippet": sn.get_text(" ", strip=True) if sn else "",
                        }
                    )
                return hits
    return []


async def grounded_web_search_json(
    prompt: str,
    *,
    search_query_hint: str = "",
    injected_client: Any = None,
    timeout_s: float = 28.0,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Run grounded live web search and return (parsed_json, verified_url_chunks)."""
    if injected_client is not None and hasattr(injected_client, "aio") and hasattr(injected_client.aio, "models"):
        from google.genai import types

        resp = await asyncio.wait_for(
            injected_client.aio.models.generate_content(
                model=_env("LIBRARY_SEARCH_MODEL") or "gemini-3.8-flash",
                contents=prompt,
                config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.0),
            ),
            timeout_s,
        )
        chunks: list[dict[str, str]] = []
        cands = getattr(resp, "candidates", None) or []
        if cands and getattr(cands[0], "grounding_metadata", None):
            for ch in getattr(cands[0].grounding_metadata, "grounding_chunks", None) or []:
                web = getattr(ch, "web", None)
                if web and getattr(web, "uri", None):
                    chunks.append({"title": str(getattr(web, "title", "") or ""), "url": str(web.uri)})
        if not chunks:
            return {}, []
        try:
            return json.loads(_strip_json_fences(getattr(resp, "text", "") or "{}")), chunks
        except json.JSONDecodeError:
            return {}, []

    status = detect_provider_status()
    if not status.has_key:
        return {}, []

    # 1. Open-source / API search backends (SearXNG, keyless DuckDuckGo, Tavily, Serper) + active LLM parser
    if status.search_backend in {"tavily", "serper", "searxng", "duckduckgo"} and search_query_hint:
        hits = await _search_web_open_backends(status.search_backend, search_query_hint)
        if not hits:
            return {}, []
        evidence_block = "\n".join(
            f"[{i}] {h['title']} ({h['url']}): {h['snippet'][:380]}" for i, h in enumerate(hits)
        )
        grounded_prompt = (
            f"{prompt}\n\nUSE ONLY THE LIVE SEARCH RESULTS BELOW (if no explicit price appears in these snippets, return null):\n{evidence_block}"
        )
        txt = await simple_text_chat(grounded_prompt, status=status, json_mode=True)
        try:
            return json.loads(_strip_json_fences(txt)), [{"title": h["title"], "url": h["url"]} for h in hits]
        except json.JSONDecodeError:
            return {}, []

    # 2. Gemini Google Search Grounding
    if status.provider == "gemini":
        from google.genai import types

        client = _gemini_client()
        resp = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=status.vision_model,
                contents=prompt,
                config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.0),
            ),
            timeout_s,
        )
        chunks = []
        cands = getattr(resp, "candidates", None) or []
        if cands and getattr(cands[0], "grounding_metadata", None):
            for ch in getattr(cands[0].grounding_metadata, "grounding_chunks", None) or []:
                web = getattr(ch, "web", None)
                if web and getattr(web, "uri", None):
                    chunks.append({"title": str(getattr(web, "title", "") or ""), "url": str(web.uri)})
        if not chunks:
            return {}, []
        try:
            return json.loads(_strip_json_fences(resp.text or "{}")), chunks
        except json.JSONDecodeError:
            return {}, []

    # 3. OpenAI Responses API web_search
    if status.provider == "openai":
        client = _openai_client("openai")
        resp = await asyncio.wait_for(
            client.responses.create(
                model=_env("OPENAI_SEARCH_MODEL") or "gpt-4o-mini",
                tools=[{"type": "web_search"}],
                include=["web_search_call.action.sources"],
                input=prompt,
            ),
            timeout_s,
        )
        chunks = []
        seen_urls: set[str] = set()
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", "") == "message":
                for part in getattr(item, "content", None) or []:
                    for ann in getattr(part, "annotations", None) or []:
                        if getattr(ann, "type", "") == "url_citation" and getattr(ann, "url", None):
                            u = str(ann.url)
                            if u not in seen_urls:
                                seen_urls.add(u)
                                chunks.append({"title": str(getattr(ann, "title", "") or ""), "url": u})
            elif getattr(item, "type", "") == "web_search_call":
                action = getattr(item, "action", None)
                for src in getattr(action, "sources", None) or []:
                    u = str(getattr(src, "url", "") or "")
                    if u and u not in seen_urls:
                        seen_urls.add(u)
                        chunks.append({"title": str(getattr(src, "title", "") or ""), "url": u})
        if not chunks:
            return {}, []
        try:
            return json.loads(_strip_json_fences(getattr(resp, "output_text", "") or "{}")), chunks
        except json.JSONDecodeError:
            return {}, []

    # 4. OpenRouter web plugin
    if status.provider == "openrouter":
        client = _openai_client("openrouter")
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=status.vision_model,
                messages=[{"role": "user", "content": prompt}],
                extra_body={"plugins": [{"id": "web", "max_results": 5}]},
                temperature=0.0,
            ),
            timeout_s,
        )
        msg = resp.choices[0].message
        annotations = getattr(msg, "annotations", None) or []
        chunks = []
        for ann in annotations:
            uc = ann.get("url_citation") if isinstance(ann, dict) else getattr(ann, "url_citation", None)
            if uc:
                u = uc.get("url") if isinstance(uc, dict) else getattr(uc, "url", "")
                t = uc.get("title") if isinstance(uc, dict) else getattr(uc, "title", "")
                if u:
                    chunks.append({"title": str(t or ""), "url": str(u)})
        if not chunks:
            return {}, []
        try:
            return json.loads(_strip_json_fences(msg.content or "{}")), chunks
        except json.JSONDecodeError:
            return {}, []

    return {}, []


async def simple_text_chat(prompt: str, *, status: Optional[ProviderStatus] = None, json_mode: bool = False) -> str:
    st = status or detect_provider_status()
    if st.provider == "ollama":
        return await ollama_chat_json(prompt, model=st.vision_model, schema_dict=None, temperature=0.0, timeout_s=45.0)
    if st.provider in _OPENAI_STYLE_PROVIDERS:
        client = _openai_client(st.provider)
        kwargs: dict[str, Any] = {
            "model": st.vision_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        if json_mode and st.provider in {"openai", "groq", "ollama", "together", "mistral"}:
            kwargs["response_format"] = {"type": "json_object"}
        r = await client.chat.completions.create(**kwargs)
        return r.choices[0].message.content or ""
    if st.provider == "anthropic":
        async with httpx.AsyncClient(timeout=20.0) as http:
            r = await http.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": _env("ANTHROPIC_API_KEY"),
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={"model": st.vision_model, "max_tokens": 1200, "temperature": 0.0, "messages": [{"role": "user", "content": prompt}]},
            )
            r.raise_for_status()
            return "".join(p.get("text", "") for p in r.json().get("content", []) if p.get("type") == "text")
    return ""


async def transcribe_pcm16_audio(pcm16_bytes: bytes, sample_rate: int = 16000) -> str:
    """Transcribe raw PCM16 mono audio via Groq Whisper or OpenAI Whisper."""
    status = detect_provider_status()
    if not pcm16_bytes or status.stt_backend not in {"groq_whisper", "openai_whisper"}:
        return ""

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16_bytes)
    wav_buf.name = "speech.wav"
    wav_buf.seek(0)

    if status.stt_backend == "groq_whisper":
        client = _openai_client("groq")
        tr = await client.audio.transcriptions.create(model="whisper-large-v3-turbo", file=wav_buf)
        return str(getattr(tr, "text", "") or "").strip()

    client = _openai_client("openai")
    tr = await client.audio.transcriptions.create(model="whisper-1", file=wav_buf)
    return str(getattr(tr, "text", "") or "").strip()


async def synthesize_pcm24_speech(text: str) -> Optional[bytes]:
    """Synthesize 24kHz PCM16 audio via OpenAI TTS when OPENAI_API_KEY is available."""
    if not _env("OPENAI_API_KEY") or not text.strip():
        return None
    try:
        client = _openai_client("openai")
        resp = await client.audio.speech.create(
            model=_env("OPENAI_TTS_MODEL") or "gpt-4o-mini-tts",
            voice=_env("OPENAI_VOICE") or "alloy",
            input=text.strip()[:800],
            response_format="pcm",
        )
        return resp.read()
    except Exception:
        return None
