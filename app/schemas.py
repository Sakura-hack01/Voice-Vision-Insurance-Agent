"""Strict Pydantic data contracts for the Library Contents Claim Agent.

Every output field from the assignment Output Contract is preserved verbatim.
Additional provenance, telemetry, geometry, and cost-audit fields are attached
without dropping or mutating required keys.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


BookStatus = Literal["identified", "unidentified", "needs_appraisal"]
ItemStatus = Literal["priced", "range", "needs_appraisal"]
ConditionGrade = Literal["fine", "very_good", "good", "fair", "worn", "unknown"]


class SweepMetadata(BaseModel):
    id: str
    captured_at: str
    device: str = "browser-camera"
    duration_s: float = 0.0
    country: str = "US"
    currency: str = "USD"
    live_model: str = ""
    vision_model: str = ""


class RoomGeometry(BaseModel):
    length_m: float = 0.0
    width_m: float = 0.0
    height_m: float = 0.0
    floor_area_m2: float = 0.0
    wall_area_m2: float = 0.0
    shelved_wall_area_m2: float = 0.0
    scale_method: str = ""
    confidence: float = 0.0
    # Extended traceable fields (additive to contract)
    floor_area_sqft: float = 0.0
    wall_area_sqft: float = 0.0
    shelved_wall_area_sqft: float = 0.0
    shape_type: Literal["rectangle", "L_shape", "polygon", "unknown"] = "unknown"
    shape_handling: str = ""
    perimeter_m: float = 0.0
    polygon_vertices_m: list[list[float]] = Field(default_factory=list)
    wall_segments: list[dict[str, Any]] = Field(default_factory=list)
    svg_floorplan: str = ""


class BookReplacementCost(BaseModel):
    amount: Optional[float] = 0.0
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    converted: bool = False
    original_amount: Optional[float] = None
    original_currency: str = ""
    fx_rate: Optional[float] = None
    fx_source: str = ""


class BookUsedValue(BaseModel):
    amount: Optional[float] = 0.0
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    condition_assumed: str = ""
    converted: bool = False
    original_amount: Optional[float] = None
    original_currency: str = ""
    fx_rate: Optional[float] = None
    fx_source: str = ""


class BookRecord(BaseModel):
    id: str
    shelf: str = ""
    position: int = 0
    frame_ref: str = ""
    status: BookStatus = "unidentified"
    title: str = ""
    author: str = ""
    edition: str = ""
    isbn: str = ""
    spine_height_cm: float = 0.0
    spine_thickness_cm: float = 0.0
    id_confidence: float = 0.0
    replacement_cost: BookReplacementCost = Field(default_factory=BookReplacementCost)
    used_value: BookUsedValue = Field(default_factory=BookUsedValue)
    # Extended provenance & condition fields
    publisher: str = ""
    publication_year: str = ""
    raw_spine_text: str = ""
    orientation: Literal["vertical", "horizontal_stack", "tilted"] = "vertical"
    condition_grade: ConditionGrade = "unknown"
    condition_notes: str = ""
    scale_method: str = ""
    appraisal_reason: str = ""
    excluded_by_user: bool = False
    bbox_norm: list[int] = Field(default_factory=list)  # [ymin, xmin, ymax, xmax] 0..1000
    crop_ref: str = ""


class DimensionsCm(BaseModel):
    w: float = 0.0
    h: float = 0.0
    d: float = 0.0


class ItemReplacementCost(BaseModel):
    low: Optional[float] = 0.0
    high: Optional[float] = 0.0
    source: str = ""
    url: str = ""
    retrieved_at: str = ""
    converted: bool = False


class NonBookItem(BaseModel):
    id: str
    category: str = "other"
    description: str = ""
    brand_model: str = ""
    frame_ref: str = ""
    dimensions_cm: DimensionsCm = Field(default_factory=DimensionsCm)
    status: ItemStatus = "range"
    replacement_cost: ItemReplacementCost = Field(default_factory=ItemReplacementCost)
    confidence: float = 0.0
    # Extended fields
    material: str = ""
    is_artwork_or_portrait: bool = False
    user_confirmed_print: Optional[bool] = None
    wall_id: str = ""
    excluded_by_user: bool = False
    bbox_norm: list[int] = Field(default_factory=list)


class PacketTotals(BaseModel):
    book_count: int = 0
    books_identified: int = 0
    books_unidentified: int = 0
    shelf_run_m: float = 0.0
    books_replacement_cost: float = 0.0
    books_used_value: float = 0.0
    items_replacement_cost_low: float = 0.0
    items_replacement_cost_high: float = 0.0
    excluded_from_totals: int = 0
    # Extended counts
    books_needs_appraisal: int = 0
    items_count: int = 0
    items_needs_appraisal: int = 0
    currency: str = "USD"


class ReviewQueueItem(BaseModel):
    ref_id: str
    reason: str
    category: str = "review"
    frame_ref: str = ""


class StageMetrics(BaseModel):
    stage: str
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    details: str = ""


class ClaimPacket(BaseModel):
    sweep: SweepMetadata
    room: RoomGeometry = Field(default_factory=RoomGeometry)
    books: list[BookRecord] = Field(default_factory=list)
    items: list[NonBookItem] = Field(default_factory=list)
    totals: PacketTotals = Field(default_factory=PacketTotals)
    review_queue: list[ReviewQueueItem] = Field(default_factory=list)
    # Extended auditability & performance telemetry
    stage_metrics: list[StageMetrics] = Field(default_factory=list)
    total_estimated_cost_usd: float = 0.0
    total_processing_s: float = 0.0
    audit_findings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class FrameQualityReport(BaseModel):
    frame_id: str
    timestamp_s: float
    width: int
    height: int
    laplacian_var: float
    mean_luma: float
    overexposed_ratio: float
    pan_speed_px: float
    is_blurry: bool
    has_glare: bool
    is_too_dark: bool
    is_panning_fast: bool
    quality_score: float
    guidance_hint: str = ""
    saved_path: str = ""
