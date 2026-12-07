"""Tests for locale-aware pricing, FX conversion, grounding URL verification, and appraisal thresholds."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from app.pricing import _parse_structured_offers_from_html, price_book, price_non_book_item
from app.schemas import BookRecord, NonBookItem


def _fake_grounded_client(payload: dict, chunks: list[dict]):
    resp = NS(
        text=json.dumps(payload),
        candidates=[
            NS(
                grounding_metadata=NS(
                    grounding_chunks=[NS(web=NS(title=c["title"], uri=c["uri"])) for c in chunks]
                )
            )
        ],
    )
    return NS(aio=NS(models=NS(generate_content=AsyncMock(return_value=resp))))


def test_ungrounded_prices_are_rejected_and_never_returned():
    book = BookRecord(id="b1", status="identified", title="Dune", author="Frank Herbert", id_confidence=0.9)
    # Model returns numbers, but grounding_chunks is EMPTY -> MUST reject!
    client = _fake_grounded_client(
        {
            "new_price_amount": 19.99,
            "new_price_currency": "USD",
            "new_retailer_name": "MadeUp",
            "used_price_amount": 9.99,
            "used_price_currency": "USD",
            "used_retailer_name": "MadeUpUsed",
        },
        chunks=[],
    )
    with (
        patch("app.pricing._fetch_google_books_price", new=AsyncMock(return_value=None)),
        patch("app.pricing._fetch_keyless_bookstore_prices", new=AsyncMock(return_value=(None, None))),
    ):
        priced = asyncio.run(price_book(book, country="US", currency="USD", genai_client=client))
    assert (priced.replacement_cost.amount or 0.0) == 0.0
    assert (priced.used_value.amount or 0.0) == 0.0


def test_locale_switching_and_fx_conversion_labeling():
    book = BookRecord(id="b1", status="identified", title="Dune", author="Frank Herbert", id_confidence=0.95)
    # Simulate foreign USD price found while policyholder locale is GB / GBP
    client = _fake_grounded_client(
        {
            "new_price_amount": 20.0,
            "new_price_currency": "USD",
            "new_retailer_name": "Bookshop.org",
            "used_price_amount": 10.0,
            "used_price_currency": "GBP",
            "used_retailer_name": "World of Books",
            "used_condition_assumed": "Good",
        },
        chunks=[
            {"title": "Bookshop.org", "uri": "https://bookshop.org/p/books/dune"},
            {"title": "World of Books", "uri": "https://wob.com/dune"},
        ],
    )
    with patch("app.pricing.get_fx_rate", new=AsyncMock(side_effect=lambda s, d: (0.80, "frankfurter.dev (ECB)", "2026-12-07") if s != d else (1.0, "identity", "2026-12-07"))):
        priced = asyncio.run(price_book(book, country="GB", currency="GBP", genai_client=client))

    assert priced.replacement_cost.amount == 16.0
    assert priced.replacement_cost.converted is True
    assert priced.replacement_cost.original_currency == "USD"
    assert priced.used_value.amount == 10.0
    assert priced.used_value.converted is False
    assert priced.used_value.url == "https://wob.com/dune"


def test_high_value_book_routes_to_needs_appraisal():
    book = BookRecord(id="b1", status="identified", title="Rare First Edition Folio", author="Author", id_confidence=0.9)
    client = _fake_grounded_client(
        {
            "new_price_amount": 450.0,
            "new_price_currency": "USD",
            "new_retailer_name": "AbeBooks",
            "used_price_amount": 380.0,
            "used_price_currency": "USD",
            "used_retailer_name": "AbeBooks",
        },
        chunks=[{"title": "AbeBooks", "uri": "https://abebooks.com/rare"}],
    )
    with patch("app.pricing.get_fx_rate", new=AsyncMock(return_value=(1.0, "identity", "2026-12-07"))):
        priced = asyncio.run(price_book(book, country="US", currency="USD", genai_client=client))

    assert priced.status == "needs_appraisal"
    assert (priced.replacement_cost.amount or 0.0) == 0.0
    assert "threshold" in priced.appraisal_reason.lower()


def test_artwork_defaults_to_appraisal_unless_confirmed_print():
    art = NonBookItem(id="i1", category="portrait_art", description="Framed oil portrait", is_artwork_or_portrait=True, user_confirmed_print=None)
    client = _fake_grounded_client({"low_amount": 50, "high_amount": 90, "currency": "USD"}, chunks=[{"title": "Shop", "uri": "https://shop.com/art"}])
    res_unconfirmed = asyncio.run(price_non_book_item(art, country="US", currency="USD", genai_client=client))
    assert res_unconfirmed.status == "needs_appraisal"

    art.user_confirmed_print = True
    res_print = asyncio.run(price_non_book_item(art, country="US", currency="USD", genai_client=client))
    assert res_print.status == "range"
    assert res_print.replacement_cost.low == 50.0


def test_jsonld_structured_offers_parser_requires_book_match():
    good_html = """<html><head><title>Dune by Frank Herbert</title>
    <script type="application/ld+json">
    {"@type":"Product","name":"Dune","offers":[
      {"@type":"Offer","price":14.99,"priceCurrency":"GBP","itemCondition":"http://schema.org/NewCondition","availability":"http://schema.org/InStock"},
      {"@type":"AggregateOffer","lowPrice":6.50,"priceCurrency":"GBP","itemCondition":"https://schema.org/UsedCondition"}
    ]}
    </script></head></html>"""
    new_hit, used_hit = _parse_structured_offers_from_html(good_html, "https://www.worldofbooks.com/en-gb/products/dune", "Dune", "9780340960196", "2026-12-07T00:00:00+00:00")
    assert new_hit and new_hit["amount"] == 14.99 and new_hit["currency"] == "GBP"
    assert used_hit and used_hit["amount"] == 6.50 and used_hit["currency"] == "GBP"

    mismatch_html = """<html><head><title>Blender Spare Blade</title>
    <script type="application/ld+json">{"@type":"Product","name":"Blender","offers":[{"@type":"Offer","price":19.0,"priceCurrency":"USD"}]}</script></head></html>"""
    nh2, uh2 = _parse_structured_offers_from_html(mismatch_html, "https://example.com/blender", "Dune", "9780340960196", "2026-12-07T00:00:00+00:00")
    assert nh2 is None and uh2 is None
