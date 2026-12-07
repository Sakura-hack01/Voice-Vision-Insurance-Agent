"""Tests for the pass-bar ground-truth evaluation scorer."""

from __future__ import annotations

from app.cli import score_against_ground_truth
from app.schemas import (
    BookRecord,
    BookReplacementCost,
    ClaimPacket,
    NonBookItem,
    PacketTotals,
    RoomGeometry,
    SweepMetadata,
)


def test_pass_bar_evaluator():
    pkt = ClaimPacket(
        sweep=SweepMetadata(id="s1", captured_at="2026-12-07T00:00:00Z"),
        room=RoomGeometry(floor_area_m2=15.0, wall_area_m2=42.0),
        books=[
            BookRecord(
                id="b1",
                status="identified",
                title="Dune",
                spine_height_cm=21.5,
                id_confidence=0.95,
                replacement_cost=BookReplacementCost(amount=18.0, url="https://a.com"),
            ),
            BookRecord(
                id="b2",
                status="identified",
                title="1984",
                spine_height_cm=19.8,
                id_confidence=0.92,
                replacement_cost=BookReplacementCost(amount=12.0, url="https://b.com"),
            ),
        ],
        items=[NonBookItem(id="i1", category="shelving", description="Oak bookcase")],
        totals=PacketTotals(book_count=2, books_identified=2),
        total_processing_s=12.5,
    )
    gt = {
        "true_book_count": 2,
        "legible_titles": ["Dune", "1984"],
        "spine_dimensions_sample": [{"title": "Dune", "height_cm": 21.0}],
        "book_prices_sample": [{"title": "Dune", "replacement_cost": 20.0}],
        "non_book_items": [{"category": "shelving", "description": "Bookcase"}],
        "floor_area_m2": 14.5,
        "wall_area_m2": 40.0,
    }
    res = score_against_ground_truth(pkt, gt)
    assert res["book_count"]["pass"] is True
    assert res["title_id"]["pass"] is True
    assert res["spine_dimensions"]["pass"] is True
    assert res["book_prices"]["pass"] is True
    assert res["non_book_items"]["pass"] is True
    assert res["floor_area"]["pass"] is True
    assert res["wall_area"]["pass"] is True
    assert res["time_to_packet"]["pass"] is True
