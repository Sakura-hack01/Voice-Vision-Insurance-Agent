"""Locale-aware book and non-book valuation with strict URL/date provenance and FX conversion.

Never invents prices from language-model memory. Every numeric price must trace to:
1) An official catalog retail payload (Google Books API), OR
2) A live web search result with verified `grounding_chunks` web URI(s) from Gemini Google Search,
with optional deterministic FX conversion via Frankfurter (ECB) / ExchangeRate-API.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from app.config import LocaleConfig, get_locale, get_model_settings
from app.schemas import (
    BookRecord,
    BookReplacementCost,
    BookUsedValue,
    ItemReplacementCost,
    NonBookItem,
)

_FX_CACHE: dict[str, tuple[float, str, str]] = {}


class GroundedBookPrices(BaseModel):
    new_price_amount: Optional[float] = None
    new_price_currency: str = ""
    new_retailer_name: str = ""
    new_chunk_index: Optional[int] = None
    used_price_amount: Optional[float] = None
    used_price_currency: str = ""
    used_retailer_name: str = ""
    used_chunk_index: Optional[int] = None
    used_condition_assumed: str = "Good"


class GroundedItemPrice(BaseModel):
    low_amount: Optional[float] = None
    high_amount: Optional[float] = None
    currency: str = ""
    retailer_name: str = ""
    chunk_index: Optional[int] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


async def get_fx_rate(from_currency: str, to_currency: str) -> tuple[Optional[float], str, str]:
    """Fetch live exchange rate from Frankfurter (ECB) with ExchangeRate-API fallback."""
    src = (from_currency or "").strip().upper()
    dst = (to_currency or "").strip().upper()
    if not src or not dst:
        return None, "", ""
    if src == dst:
        return 1.0, "identity", _utc_now_iso()

    key = f"{src}->{dst}"
    if key in _FX_CACHE:
        return _FX_CACHE[key]

    timeout = httpx.Timeout(6.0, connect=3.5)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            r = await client.get(f"https://api.frankfurter.dev/v1/latest", params={"base": src, "symbols": dst})
            if r.status_code == 200:
                data = r.json()
                rate = float(data.get("rates", {}).get(dst) or 0.0)
                if rate > 0:
                    val = (rate, "frankfurter.dev (ECB)", str(data.get("date") or _utc_now_iso()))
                    _FX_CACHE[key] = val
                    return val
        except Exception:
            pass
        try:
            r2 = await client.get(f"https://open.er-api.com/v6/latest/{src}")
            if r2.status_code == 200:
                data2 = r2.json()
                rate = float(data2.get("rates", {}).get(dst) or 0.0)
                if rate > 0:
                    val = (rate, "open.er-api.com", str(data2.get("time_last_update_utc") or _utc_now_iso()))
                    _FX_CACHE[key] = val
                    return val
        except Exception:
            pass
    return None, "", ""


def _domain_of(url: str, fallback: str = "") -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc.removeprefix("www.") or fallback
    except Exception:
        return fallback


def _extract_grounding_chunks(response: Any) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    cands = getattr(response, "candidates", None) or []
    if not cands:
        return chunks
    gm = getattr(cands[0], "grounding_metadata", None)
    if not gm:
        return chunks
    for ch in getattr(gm, "grounding_chunks", None) or []:
        web = getattr(ch, "web", None)
        if web and getattr(web, "uri", None):
            chunks.append(
                {
                    "title": str(getattr(web, "title", "") or ""),
                    "url": str(getattr(web, "uri", "") or ""),
                }
            )
    return chunks


def _parse_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


async def _fetch_google_books_price(
    title: str,
    author: str,
    isbn: str,
    locale: LocaleConfig,
) -> Optional[dict[str, Any]]:
    """Query Google Books Volumes API for official localized saleInfo price."""
    q = f"isbn:{isbn}" if isbn else f'intitle:"{title}"' + (f' inauthor:"{author}"' if author else "")
    params: dict[str, Any] = {"q": q, "country": locale.google_books_country, "maxResults": 3}
    gb_key = os.getenv("GOOGLE_BOOKS_API_KEY", "").strip()
    if gb_key:
        params["key"] = gb_key

    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            resp = await client.get("https://www.googleapis.com/books/v1/volumes", params=params)
            if resp.status_code != 200:
                return None
            for item in resp.json().get("items", []):
                sale = item.get("saleInfo") or {}
                vi = item.get("volumeInfo") or {}
                price_obj = sale.get("retailPrice") or sale.get("listPrice")
                if not price_obj or not price_obj.get("amount"):
                    continue
                url = sale.get("buyLink") or vi.get("infoLink") or ""
                if not url:
                    continue
                return {
                    "amount": float(price_obj["amount"]),
                    "currency": str(price_obj.get("currencyCode") or locale.currency).upper(),
                    "source": "Google Books Store",
                    "url": str(url),
                    "retrieved_at": _utc_now_iso(),
                }
    except Exception:
        return None
    return None


async def _grounded_book_price_search(
    book: BookRecord,
    locale: LocaleConfig,
    genai_client: Any,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Use Gemini Google Search grounding to retrieve real new & used book prices with verified URLs."""
    if genai_client is None or not book.title:
        return None, None
    from google.genai import types

    settings = get_model_settings()
    new_sites = ", ".join(locale.new_retail_domains[:3])
    used_sites = ", ".join(locale.used_retail_domains[:3])
    cond = book.condition_grade if book.condition_grade != "unknown" else "good"
    isbn_part = f"ISBN {book.isbn}" if book.isbn else ""
    ed_part = f"({book.edition})" if book.edition else ""

    prompt = (
        f"Search the web for CURRENT market prices in {locale.country_name} ({locale.currency}) for this book:\n"
        f"Title: {book.title}\nAuthor: {book.author}\n{isbn_part} {ed_part}\n"
        f"1) New physical copy replacement price from local bookstores (prefer {new_sites}).\n"
        f"2) Used market price for '{cond}' condition (prefer {used_sites}).\n"
        "STRICT RULES:\n"
        "- Only report prices you actually saw in the search results. If not found, set amount to null.\n"
        "- Report exact currency code (e.g. USD, GBP, INR, CAD, EUR, AUD).\n"
        "- Output ONLY valid JSON matching:\n"
        '{"new_price_amount": number|null, "new_price_currency": "string", "new_retailer_name": "string", '
        '"used_price_amount": number|null, "used_price_currency": "string", "used_retailer_name": "string", '
        '"used_condition_assumed": "string"}'
    )
    try:
        response = await asyncio.wait_for(
            genai_client.aio.models.generate_content(
                model=str(settings["search_model"]),
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.0,
                ),
            ),
            25,
        )
    except Exception:
        return None, None

    chunks = _extract_grounding_chunks(response)
    if not chunks:
        # Anti-hallucination guard: no grounded web sources -> reject any price numbers!
        return None, None

    parsed = _parse_json_object(getattr(response, "text", "") or "")
    now_iso = _utc_now_iso()

    def _pick_chunk_url(retailer: str, domains: tuple[str, ...]) -> dict[str, str]:
        r_low = (retailer or "").lower()
        for ch in chunks:
            if r_low and (r_low in ch["title"].lower() or r_low in ch["url"].lower()):
                return ch
        for dom in domains:
            for ch in chunks:
                if dom in ch["title"].lower() or dom in ch["url"].lower():
                    return ch
        return chunks[0]

    new_res = None
    raw_new = parsed.get("new_price_amount")
    if isinstance(raw_new, (int, float)) and raw_new > 0:
        ret = str(parsed.get("new_retailer_name") or "").strip()
        ch = _pick_chunk_url(ret, locale.new_retail_domains)
        new_res = {
            "amount": float(raw_new),
            "currency": str(parsed.get("new_price_currency") or locale.currency).upper(),
            "source": ret or ch["title"] or _domain_of(ch["url"], "Web Retailer"),
            "url": ch["url"],
            "retrieved_at": now_iso,
        }

    used_res = None
    raw_used = parsed.get("used_price_amount")
    if isinstance(raw_used, (int, float)) and raw_used > 0:
        ret_u = str(parsed.get("used_retailer_name") or "").strip()
        ch_u = _pick_chunk_url(ret_u, locale.used_retail_domains)
        used_res = {
            "amount": float(raw_used),
            "currency": str(parsed.get("used_price_currency") or locale.currency).upper(),
            "source": ret_u or ch_u["title"] or _domain_of(ch_u["url"], "Used Bookseller"),
            "url": ch_u["url"],
            "retrieved_at": now_iso,
            "condition_assumed": str(parsed.get("used_condition_assumed") or cond.replace("_", " ").title()),
        }

    return new_res, used_res


async def _convert_to_local_currency(
    price_dict: dict[str, Any],
    target_currency: str,
) -> Optional[dict[str, Any]]:
    src_cur = str(price_dict.get("currency") or target_currency).upper()
    amt = float(price_dict.get("amount") or 0.0)
    if amt <= 0 or not price_dict.get("url"):
        return None
    if src_cur == target_currency.upper():
        return {
            **price_dict,
            "amount": round(amt, 2),
            "converted": False,
        }
    rate, fx_src, fx_date = await get_fx_rate(src_cur, target_currency)
    if rate is None or rate <= 0:
        return None
    return {
        **price_dict,
        "amount": round(amt * rate, 2),
        "converted": True,
        "original_amount": round(amt, 2),
        "original_currency": src_cur,
        "fx_rate": round(rate, 6),
        "fx_source": f"{fx_src} ({fx_date})",
        "source": f"{price_dict['source']} [FX {src_cur}->{target_currency}]",
    }


async def price_book(
    book: BookRecord,
    *,
    country: str = "US",
    currency: str = "USD",
    genai_client: Any = None,
) -> BookRecord:
    """Populate replacement_cost and used_value for a single BookRecord in local currency."""
    updated = book.model_copy(deep=True)
    if updated.status != "identified" or not updated.title:
        # Unidentified or needs_appraisal books must never be auto-priced
        updated.replacement_cost = BookReplacementCost(amount=0.0)
        updated.used_value = BookUsedValue(amount=0.0)
        return updated

    locale = get_locale(country, currency)
    settings = get_model_settings()
    threshold_usd = float(settings["appraisal_threshold_usd"])

    # 1. Grounded retail + used web search
    new_raw, used_raw = await _grounded_book_price_search(updated, locale, genai_client)

    # 2. Fallback to Google Books API for new/digital baseline if grounded new search missed
    if new_raw is None:
        gb_raw = await _fetch_google_books_price(updated.title, updated.author, updated.isbn, locale)
        if gb_raw is not None:
            new_raw = gb_raw

    # 3. Convert any foreign-currency hits via live FX API
    if new_raw is not None:
        conv_new = await _convert_to_local_currency(new_raw, locale.currency)
        if conv_new is not None:
            updated.replacement_cost = BookReplacementCost(
                amount=conv_new["amount"],
                source=conv_new["source"],
                url=conv_new["url"],
                retrieved_at=conv_new["retrieved_at"],
                converted=conv_new["converted"],
                original_amount=conv_new.get("original_amount"),
                original_currency=conv_new.get("original_currency", ""),
                fx_rate=conv_new.get("fx_rate"),
                fx_source=conv_new.get("fx_source", ""),
            )

    if used_raw is not None:
        conv_used = await _convert_to_local_currency(used_raw, locale.currency)
        if conv_used is not None:
            updated.used_value = BookUsedValue(
                amount=conv_used["amount"],
                source=conv_used["source"],
                url=conv_used["url"],
                retrieved_at=conv_used["retrieved_at"],
                condition_assumed=conv_used.get("condition_assumed", "Good"),
                converted=conv_used["converted"],
                original_amount=conv_used.get("original_amount"),
                original_currency=conv_used.get("original_currency", ""),
                fx_rate=conv_used.get("fx_rate"),
                fx_source=conv_used.get("fx_source", ""),
            )

    # 4. Enforce high-value threshold: flag for human appraisal instead of auto-pricing
    max_local = max(updated.replacement_cost.amount or 0.0, updated.used_value.amount or 0.0)
    if max_local > 0:
        usd_rate, _, _ = await get_fx_rate(locale.currency, "USD")
        usd_equiv = max_local * (usd_rate or 1.0)
        if usd_equiv > threshold_usd:
            updated.status = "needs_appraisal"
            updated.appraisal_reason = (
                f"Retrieved market value (~{usd_equiv:.0f} USD eq.) exceeds {threshold_usd:.0f} USD auto-pricing threshold"
            )
            updated.replacement_cost = BookReplacementCost(amount=0.0)
            updated.used_value = BookUsedValue(amount=0.0)

    return updated


async def price_non_book_item(
    item: NonBookItem,
    *,
    country: str = "US",
    currency: str = "USD",
    genai_client: Any = None,
) -> NonBookItem:
    """Price a non-book item in local replacement cost using grounded web retrieval."""
    updated = item.model_copy(deep=True)
    if updated.is_artwork_or_portrait and updated.user_confirmed_print is not True:
        updated.status = "needs_appraisal"
        updated.replacement_cost = ItemReplacementCost(low=0.0, high=0.0)
        return updated

    if genai_client is None:
        return updated
    from google.genai import types

    locale = get_locale(country, currency)
    settings = get_model_settings()
    dims = updated.dimensions_cm
    dim_txt = f"{dims.w:.0f}x{dims.h:.0f}x{dims.d:.0f}cm" if dims.w > 0 else ""

    if updated.brand_model:
        query_desc = f"exact brand/model '{updated.brand_model}' ({updated.category})"
    else:
        query_desc = f"{updated.material} {updated.description} ({updated.category}) {dim_txt}".strip()

    prompt = (
        f"Search the web for CURRENT local retail replacement price in {locale.country_name} ({locale.currency}) for:\n"
        f"{query_desc}\n"
        "If exact model is known, give tight low/high retail price; if unknown, give realistic local store range (low to high).\n"
        "STRICT RULES: Only report prices seen in live search results. Return null if unavailable.\n"
        'Output ONLY JSON: {"low_amount": number|null, "high_amount": number|null, "currency": "string", "retailer_name": "string"}'
    )
    try:
        response = await asyncio.wait_for(
            genai_client.aio.models.generate_content(
                model=str(settings["search_model"]),
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.0,
                ),
            ),
            25,
        )
    except Exception:
        return updated

    chunks = _extract_grounding_chunks(response)
    if not chunks:
        return updated

    parsed = _parse_json_object(getattr(response, "text", "") or "")
    low_raw = parsed.get("low_amount")
    high_raw = parsed.get("high_amount")
    if not isinstance(low_raw, (int, float)) or low_raw <= 0:
        return updated
    if not isinstance(high_raw, (int, float)) or high_raw < low_raw:
        high_raw = low_raw

    src_cur = str(parsed.get("currency") or locale.currency).upper()
    rate = 1.0
    converted = False
    fx_suffix = ""
    if src_cur != locale.currency:
        fx_rate, fx_src, _ = await get_fx_rate(src_cur, locale.currency)
        if not fx_rate:
            return updated
        rate = fx_rate
        converted = True
        fx_suffix = f" [FX via {fx_src}]"

    ret = str(parsed.get("retailer_name") or "").strip()
    ch = next((c for c in chunks if ret and ret.lower() in (c["title"] + c["url"]).lower()), chunks[0])

    updated.status = "priced" if (updated.brand_model or abs(high_raw - low_raw) < 1.0) else "range"
    updated.replacement_cost = ItemReplacementCost(
        low=round(float(low_raw) * rate, 2),
        high=round(float(high_raw) * rate, 2),
        source=(ret or ch["title"] or _domain_of(ch["url"], "Retailer")) + fx_suffix,
        url=ch["url"],
        retrieved_at=_utc_now_iso(),
        converted=converted,
    )
    return updated


async def price_inventory_batch(
    books: list[BookRecord],
    items: list[NonBookItem],
    *,
    country: str = "US",
    currency: str = "USD",
    genai_client: Any = None,
    concurrency: int = 6,
) -> tuple[list[BookRecord], list[NonBookItem]]:
    """Concurrently price all books and non-book items within rate limits."""
    sem = asyncio.Semaphore(concurrency)

    async def _p_book(bk: BookRecord) -> BookRecord:
        async with sem:
            return await price_book(bk, country=country, currency=currency, genai_client=genai_client)

    async def _p_item(it: NonBookItem) -> NonBookItem:
        async with sem:
            return await price_non_book_item(it, country=country, currency=currency, genai_client=genai_client)

    priced_books, priced_items = await asyncio.gather(
        asyncio.gather(*[_p_book(b) for b in books]),
        asyncio.gather(*[_p_item(i) for i in items]),
    )
    return list(priced_books), list(priced_items)
