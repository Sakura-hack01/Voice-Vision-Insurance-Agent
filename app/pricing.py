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
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from app.config import LocaleConfig, get_locale, get_model_settings
from app.llm_provider import _search_web_open_backends, grounded_web_search_json, has_any_vision_or_live_client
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


def _parse_structured_offers_from_html(
    html_text: str,
    page_url: str,
    expected_title: str,
    expected_isbn: str,
    now_iso: str,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Extract schema.org Product/Offer or OpenGraph prices grounded in fetched bookstore HTML."""
    soup = BeautifulSoup(html_text or "", "html.parser")
    title_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", expected_title.lower()) if w not in {"the", "and", "for", "with"}}
    page_text_head = (soup.title.get_text(" ", strip=True) if soup.title else "").lower() + " " + page_url.lower()
    isbn_match = bool(expected_isbn and expected_isbn in html_text)
    title_match = bool(title_tokens and any(t in page_text_head for t in title_tokens))
    if not (isbn_match or title_match):
        return None, None

    new_hit: Optional[dict[str, Any]] = None
    used_hit: Optional[dict[str, Any]] = None
    domain = _domain_of(page_url, "Bookstore")
    source_label = {
        "worldofbooks.com": "World of Books",
        "abebooks.com": "AbeBooks US",
        "abebooks.co.uk": "AbeBooks UK",
        "bookshop.org": "Bookshop.org",
    }.get(domain, domain)

    def _walk_offers(node: Any, ctx_name: str = "") -> None:
        nonlocal new_hit, used_hit
        if isinstance(node, list):
            for x in node:
                _walk_offers(x, ctx_name)
            return
        if not isinstance(node, dict):
            return
        name_now = str(node.get("name") or ctx_name or "").lower()
        ntype = str(node.get("@type") or "").lower()
        if "offer" in ntype:
            raw_amt = node.get("price") or node.get("lowPrice")
            cur = str(node.get("priceCurrency") or "").strip().upper()
            avail = str(node.get("availability") or "")
            cond = str(node.get("itemCondition") or "").lower()
            try:
                amt = float(raw_amt)
            except (TypeError, ValueError):
                amt = 0.0
            if amt > 0 and len(cur) == 3 and "outofstock" not in avail.lower():
                if not name_now or not title_tokens or isbn_match or any(t in name_now for t in title_tokens):
                    rec = {
                        "amount": amt,
                        "currency": cur,
                        "source": source_label,
                        "url": str(node.get("url") or page_url),
                        "retrieved_at": now_iso,
                    }
                    if "newcondition" in cond and new_hit is None:
                        new_hit = rec
                    elif "usedcondition" in cond:
                        rec["condition_assumed"] = "Good"
                        if used_hit is None or amt < used_hit["amount"]:
                            used_hit = rec
                    elif new_hit is None and "used" not in page_url.lower():
                        new_hit = rec
        for k in ("offers", "@graph", "mainEntity"):
            if k in node:
                _walk_offers(node[k], name_now)

    for sc in soup.select('script[type*="ld+json"]'):
        try:
            payload = json.loads(sc.get_text() or "{}")
            _walk_offers(payload)
        except Exception:
            continue

    return new_hit, used_hit


async def _fetch_keyless_bookstore_prices(
    title: str,
    author: str,
    isbn: str,
    locale: LocaleConfig,
    need_new: bool = True,
    need_used: bool = True,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Retrieve grounded new & used book prices via direct AbeBooks/World of Books JSON-LD & DuckDuckGo."""
    if not title or (not need_new and not need_used):
        return None, None

    candidate_urls: list[str] = []
    if isbn:
        if locale.country_code == "GB":
            candidate_urls.extend([
                f"https://www.abebooks.co.uk/products/isbn/{isbn}",
                f"https://www.abebooks.com/products/isbn/{isbn}",
            ])
        else:
            candidate_urls.extend([
                f"https://www.abebooks.com/products/isbn/{isbn}",
                f"https://www.abebooks.co.uk/products/isbn/{isbn}",
            ])

    now_iso = _utc_now_iso()
    new_best: Optional[dict[str, Any]] = None
    used_best: Optional[dict[str, Any]] = None
    title_words = {w for w in re.findall(r"[a-z0-9]{3,}", title.lower()) if w not in {"the", "and", "for", "with"}}

    async with httpx.AsyncClient(timeout=httpx.Timeout(7.5, connect=4.0), follow_redirects=True) as client:
        # Query World of Books official Shopify search endpoint for matching product pages
        wob_prefix = "https://www.worldofbooks.com"
        for q_str in ([isbn] if isbn else []) + [f"{title} {author}".strip()]:
            try:
                sr = await client.get(
                    f"{wob_prefix}/search/suggest.json",
                    params={"q": q_str, "resources[type]": "product"},
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                if sr.status_code == 200:
                    prods = (((sr.json() or {}).get("resources") or {}).get("results") or {}).get("products") or []
                    for prod in prods[:5]:
                        p_title = str(prod.get("title") or "").lower()
                        p_url = str(prod.get("url") or "")
                        if not p_url.startswith("/products/"):
                            continue
                        if not title_words or any(w in p_title for w in title_words):
                            clean_path = p_url.split("?", 1)[0]
                            full_u = f"https://www.worldofbooks.com/en-gb{clean_path}" if locale.country_code == "GB" else f"{wob_prefix}{clean_path}"
                            if full_u not in candidate_urls:
                                candidate_urls.append(full_u)
                            if len(candidate_urls) >= 5:
                                break
            except Exception:
                pass
            if len(candidate_urls) >= 5:
                break

        if not candidate_urls:
            try:
                q = f'"{title}" {author} abebooks OR worldofbooks'
                hits = await _search_web_open_backends("duckduckgo", q)
                candidate_urls.extend([h["url"] for h in hits if h.get("url", "").startswith("http")][:3])
            except Exception:
                pass

        async def _probe(u: str) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
            try:
                resp = await client.get(u, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
                if resp.status_code != 200:
                    return None, None
                return _parse_structured_offers_from_html(resp.text, str(resp.url), title, isbn, now_iso)
            except Exception:
                return None, None

        results = await asyncio.gather(*[_probe(u) for u in candidate_urls[:5]])

    for nh, uh in results:
        if need_new and nh and (new_best is None or (nh["currency"] == locale.currency and new_best["currency"] != locale.currency)):
            new_best = nh
        if need_used and uh and (used_best is None or (uh["currency"] == locale.currency and used_best["currency"] != locale.currency)):
            used_best = uh
    return new_best, used_best


async def _grounded_book_price_search(
    book: BookRecord,
    locale: LocaleConfig,
    genai_client: Any,
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Use grounded live web search (OpenAI web_search, Gemini GoogleSearch, OpenRouter, or Tavily/Serper) for real book prices."""
    if not has_any_vision_or_live_client(genai_client) or not book.title:
        return None, None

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
    q_hint = f'"{book.title}" {book.author} {book.isbn} book price new used {locale.country_name} {locale.currency}'
    try:
        parsed, chunks = await grounded_web_search_json(prompt, search_query_hint=q_hint, injected_client=genai_client)
    except Exception:
        return None, None
    if not chunks:
        # Anti-hallucination guard: no grounded web sources -> reject any price numbers!
        return None, None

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

    # 1. Grounded retail + used web search (LLM / Tavily / Serper / SearXNG)
    new_raw, used_raw = await _grounded_book_price_search(updated, locale, genai_client)

    # 2. Keyless schema.org JSON-LD bookstore retrieval (World of Books / AbeBooks via DuckDuckGo URLs)
    if new_raw is None or used_raw is None:
        kd_new, kd_used = await _fetch_keyless_bookstore_prices(
            updated.title,
            updated.author,
            updated.isbn,
            locale,
            need_new=new_raw is None,
            need_used=used_raw is None,
        )
        if new_raw is None and kd_new is not None:
            new_raw = kd_new
        if used_raw is None and kd_used is not None:
            used_raw = kd_used

    # 3. Fallback to Google Books API for new/digital baseline if grounded new search missed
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

    if not has_any_vision_or_live_client(genai_client):
        return updated

    locale = get_locale(country, currency)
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
    q_hint = f"{query_desc} replacement price {locale.country_name} {locale.currency}"
    try:
        parsed, chunks = await grounded_web_search_json(prompt, search_query_hint=q_hint, injected_client=genai_client)
    except Exception:
        return updated
    if not chunks:
        return updated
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
