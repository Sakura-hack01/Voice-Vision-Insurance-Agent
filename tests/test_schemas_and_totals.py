"""Tests for strict Output Contract adherence, deterministic totals, price URL integrity, and RISD reports."""

from __future__ import annotations

import json
from pathlib import Path

from app.packet import (
    enforce_price_integrity_and_compute_totals,
    export_contract_json,
    render_risd_html_report,
    render_risd_pdf_report,
    run_independent_auditor,
    save_packet_bundle,
)
from app.schemas import (
    BookRecord,
    BookReplacementCost,
    BookUsedValue,
    ClaimPacket,
    DimensionsCm,
    ItemReplacementCost,
    NonBookItem,
    RoomGeometry,
    SweepMetadata,
)


def _sample_packet() -> ClaimPacket:
    return ClaimPacket(
        sweep=SweepMetadata(id="swp_test", captured_at="2026-12-07T14:00:00Z", duration_s=125.0, country="US", currency="USD"),
        room=RoomGeometry(
            length_m=4.2,
            width_m=3.5,
            height_m=2.7,
            floor_area_m2=14.7,
            wall_area_m2=41.58,
            shelved_wall_area_m2=4.0,
            scale_method="aruco_marker:10cm",
            confidence=0.92,
            floor_area_sqft=158.23,
            wall_area_sqft=447.56,
            shape_type="rectangle",
            shape_handling="4-wall rectangle",
        ),
        books=[
            BookRecord(
                id="b1",
                shelf="shelf_1",
                position=1,
                frame_ref="frames/frame_0001_t005s.jpg",
                status="identified",
                title="Dune",
                author="Frank Herbert",
                isbn="9780441172719",
                spine_height_cm=21.0,
                spine_thickness_cm=3.5,
                id_confidence=0.94,
                replacement_cost=BookReplacementCost(amount=18.99, source="Bookshop.org", url="https://bookshop.org/dune", retrieved_at="2026-12-07T14:01:00Z"),
                used_value=BookUsedValue(amount=8.50, source="AbeBooks", url="https://abebooks.com/dune", retrieved_at="2026-12-07T14:01:00Z", condition_assumed="Good"),
            ),
            BookRecord(
                id="b2",
                shelf="shelf_1",
                position=2,
                frame_ref="frames/frame_0001_t005s.jpg",
                status="unidentified",
                spine_height_cm=23.2,
                spine_thickness_cm=2.5,
                id_confidence=0.25,
            ),
            BookRecord(
                id="b3",
                shelf="shelf_1",
                position=3,
                frame_ref="frames/frame_0001_t005s.jpg",
                status="identified",
                title="Hallucinated Price Book",
                author="Nobody",
                spine_height_cm=20.0,
                spine_thickness_cm=2.0,
                id_confidence=0.88,
                # Missing URL: must be stripped deterministically!
                replacement_cost=BookReplacementCost(amount=99.0, source="Memory", url="", retrieved_at=""),
                used_value=BookUsedValue(amount=44.0, source="Memory", url="", retrieved_at=""),
            ),
        ],
        items=[
            NonBookItem(
                id="i1",
                category="portrait_art",
                description="Oil portrait in gilt frame",
                frame_ref="frames/frame_0002_t020s.jpg",
                dimensions_cm=DimensionsCm(w=50, h=70, d=4),
                is_artwork_or_portrait=True,
                user_confirmed_print=None,
                replacement_cost=ItemReplacementCost(low=500, high=900, source="Fake", url="https://example.com"),
            ),
            NonBookItem(
                id="i2",
                category="shelving",
                description="Oak bookcase 5-shelf",
                brand_model="IKEA Billy",
                frame_ref="frames/frame_0001_t005s.jpg",
                dimensions_cm=DimensionsCm(w=80, h=202, d=28),
                status="priced",
                replacement_cost=ItemReplacementCost(low=89.0, high=89.0, source="IKEA", url="https://ikea.com/billy", retrieved_at="2026-12-07T14:01:00Z"),
            ),
        ],
    )


def test_contract_keys_and_deterministic_totals(tmp_path: Path):
    pkt = _sample_packet()
    enforce_price_integrity_and_compute_totals(pkt)
    run_independent_auditor(pkt)
    raw = export_contract_json(pkt)

    # Exact required top-level keys
    for key in ("sweep", "room", "books", "items", "totals", "review_queue"):
        assert key in raw

    # Required totals keys & strict deterministic arithmetic
    assert pkt.totals.book_count == 3
    assert pkt.totals.books_identified == 2
    assert pkt.totals.books_unidentified == 1
    assert pkt.totals.shelf_run_m == 0.08  # (3.5 + 2.5 + 2.0) / 100
    # b3's URL-less prices MUST be stripped! Only b1 counts!
    assert pkt.totals.books_replacement_cost == 18.99
    assert pkt.totals.books_used_value == 8.50
    # i1 is artwork without print confirmation -> forced needs_appraisal and excluded from totals!
    assert pkt.items[0].status == "needs_appraisal"
    assert pkt.totals.items_replacement_cost_low == 89.0
    assert pkt.totals.items_replacement_cost_high == 89.0
    assert pkt.totals.excluded_from_totals == 3  # b2 (unid), b3 (no url price), i1 (art appraisal)

    rq_ids = {r.ref_id for r in pkt.review_queue}
    assert {"b2", "b3", "i1"} <= rq_ids

    # Verify HTML & PDF generation in RISD template
    out = save_packet_bundle(pkt, tmp_path / "bundle")
    html_txt = out["html"].read_text(encoding="utf-8")
    assert "RISD Archival Contents Valuation Studio" in html_txt
    assert "#2454FF" in html_txt
    assert out["pdf"].read_bytes().startswith(b"%PDF")
    assert json.loads(out["json"].read_text(encoding="utf-8"))["totals"]["books_replacement_cost"] == 18.99
