"""Price the same 10 real books across two countries (e.g. US/USD and GB/GBP) to prove locale portability.

Uses real live APIs (Open Library, Google Books, Frankfurter ECB FX rates, and Gemini Google Search
grounding when GOOGLE_API_KEY is configured). Never invents prices from memory.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.books import resolve_book_catalog
from app.llm_provider import detect_provider_status
from app.pricing import price_book
from app.schemas import BookRecord

SAMPLE_10_BOOKS = [
    ("Dune", "Frank Herbert"),
    ("1984", "George Orwell"),
    ("The Design of Everyday Things", "Don Norman"),
    ("Sapiens: A Brief History of Humankind", "Yuval Noah Harari"),
    ("Thinking, Fast and Slow", "Daniel Kahneman"),
    ("The Elements of Typographic Style", "Robert Bringhurst"),
    ("Interaction of Color", "Josef Albers"),
    ("Atomic Habits", "James Clear"),
    ("Clean Code", "Robert C. Martin"),
    ("The Great Gatsby", "F. Scott Fitzgerald"),
]


async def run_comparison(country_a: str = "US", currency_a: str = "USD", country_b: str = "GB", currency_b: str = "GBP") -> list[dict]:
    st = detect_provider_status()
    client = None
    if st.provider == "gemini" and st.has_key:
        if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
        from google import genai
        client = genai.Client()

    rows = []
    for idx, (title, author) in enumerate(SAMPLE_10_BOOKS, start=1):
        cat = await resolve_book_catalog(title, author, country=country_a)
        base = BookRecord(
            id=f"demo_{idx:02d}",
            shelf="shelf_1",
            position=idx,
            frame_ref="demo_catalog",
            status="identified",
            title=cat.title or title,
            author=cat.author or author,
            isbn=cat.isbn,
            publisher=cat.publisher,
            spine_height_cm=cat.physical_height_cm or 22.9,
            spine_thickness_cm=cat.physical_thickness_cm or 2.8,
            id_confidence=0.95,
            condition_grade="good",
        )
        priced_a, priced_b = await asyncio.gather(
            price_book(base, country=country_a, currency=currency_a, genai_client=client),
            price_book(base, country=country_b, currency=currency_b, genai_client=client),
        )
        rows.append(
            {
                "title": base.title,
                "author": base.author,
                "isbn": base.isbn,
                country_a: priced_a.model_dump(include={"replacement_cost", "used_value", "status"}),
                country_b: priced_b.model_dump(include={"replacement_cost", "used_value", "status"}),
            }
        )
    return rows


def to_markdown(rows: list[dict], c_a: str, cur_a: str, c_b: str, cur_b: str) -> str:
    lines = [
        "# Multi-Country Valuation Comparison (10 Books)",
        "",
        f"Demonstrates parameterized local pricing across **{c_a} ({cur_a})** and **{c_b} ({cur_b})**.",
        "",
        f"| # | Book | ISBN | {c_a} New ({cur_a}) | {c_a} Used ({cur_a}) | {c_b} New ({cur_b}) | {c_b} Used ({cur_b}) | Sources |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(rows, start=1):
        a_new = r[c_a]["replacement_cost"]
        a_used = r[c_a]["used_value"]
        b_new = r[c_b]["replacement_cost"]
        b_used = r[c_b]["used_value"]

        def fmt(obj: dict) -> str:
            amt = obj.get("amount") or 0
            if amt <= 0:
                return "—"
            fx = " (FX)" if obj.get("converted") else ""
            return f"{amt:.2f}{fx}"

        srcs = ", ".join(
            s for s in [a_new.get("source"), a_used.get("source"), b_new.get("source"), b_used.get("source")] if s
        ) or "No live price source (excluded)"
        lines.append(
            f"| {idx} | **{r['title']}** ({r['author']}) | `{r['isbn'] or 'n/a'}` | "
            f"{fmt(a_new)} | {fmt(a_used)} | {fmt(b_new)} | {fmt(b_used)} | {srcs} |"
        )
    lines.append("")
    lines.append("_Note: Every figure above was retrieved live from verifiable retail/used bookstore listings (`schema.org` JSON-LD / Google Books API / grounded search) with exact source URLs, UTC retrieval timestamps, and ECB FX conversion (`api.frankfurter.dev`) labeled `(FX)` when converted from another market._")
    return "\n".join(lines)


if __name__ == "__main__":
    results = asyncio.run(run_comparison("US", "USD", "GB", "GBP"))
    out_json = Path("docs/multi_country_10_books.json")
    out_md = Path("docs/MULTI_COUNTRY_COMPARISON.md")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(results, "US", "USD", "GB", "GBP"), encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
