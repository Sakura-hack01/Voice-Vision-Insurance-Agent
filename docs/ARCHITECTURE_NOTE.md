# Architecture Note — Library Contents Claim Agent

## 1. End-to-End Pipeline Diagram

```mermaid
flowchart LR
    U[Phone / Browser Camera + Mic + IMU] -->|WS audio PCM16 + 768px video| GL[Gemini Live Agent<br/>gemini-3.8-live / 4-live]
    U -->|WS 1600px Keyframes + Orientation| FQ[CV Frame Quality Gate<br/>Laplacian / Glare / Pan Speed]
    FQ -->|CV QUALITY ALERT| GL
    FQ -->|Sharp Novel Frames| ST[(frames/*.jpg)]

    ST --> CAL[Metric Calibration<br/>ArUco / A4 / Card / Shelf / ISBN Trim]
    ST --> BK[Book Spine Pipeline<br/>CV Boxes + VLM + Upright Crop OCR]
    ST --> IT[Non-Book Item Pipeline<br/>Category + Brand + Art Appraisal Gate]
    ST --> GEO[Room Surface Geometry<br/>Wall Clustering + Cross-Ratio + Shoelace]

    BK -->|Title / Author| CAT[Catalog Resolver<br/>Open Library + Google Books]
    CAT -->|Verified ISBN + Trim| CAL
    BK & IT -->|Locale Country/Currency| PR[Grounded Pricing + FX<br/>Google Search Grounding + Frankfurter]
    CAL & BK & IT & GEO & PR --> PKT[Deterministic Packet Builder<br/>Code Totals + Review Queue + Audit]
    PKT --> OUT[claim_packet.json + RISD HTML/PDF]
```

## 2. Model & Deterministic Stage Allocation

| Stage | Engine / Model | Responsibility | Anti-Hallucination Guard |
|---|---|---|---|
| **Live Voice & Capture Steering** | `gpt-realtime` (OpenAI), `gemini-3.8-live` / `4-live` (Gemini), or Turn Voice+Vision (OpenRouter / Groq / Anthropic) | Real-time conversation, barge-in handling, proactive glare/blur/pan coaching, asking print vs. original art & locale. | Never writes totals or invents prices; calls `NON_BLOCKING` tools only. |
| **Frame Quality Telemetry** | OpenCV (`frame_quality.py`) | Computes Laplacian blur, HSV specular glare, brightness, and `phaseCorrelate` pan speed per frame in `< 3 ms`. | Suppresses motion-blurred frames from auto-keyframing. |
| **Spine Detection & Upright OCR** | `gpt-4.1-mini` / `gemini-3.8-flash` / `claude-sonnet-4-5` + OpenCV + Tesseract | Detects vertical & stacked spines; crops, rotates 90° upright, CLAHE-enhances, and batches uncertain spines into verification strips. | Strict abstention: `readability='unreadable'` or confidence `< 0.54` emits `status='unidentified'` with empty title. |
| **Catalog Resolution** | Open Library + Google Books API | Resolves legible titles/authors to canonical works, ISBN-13, publication year, and catalog physical dimensions. | Fuzzy match threshold (`token_set_ratio >= 72` title, `>= 68` author); pre-1965 flags appraisal. |
| **Non-Book & Art Gate** | Configured Vision Model + `items.py` | Extracts shelving, furniture, coffee machine, lamps, rugs, electronics, decor, and portraits/art. | `portrait_art` defaults to `needs_appraisal` unless policyholder confirms `"print"`. |
| **Metric Scale & Room Area** | OpenCV + Projective Geometry | Calibrates `cm/px` and homography; groups walls by IMU yaw or visual pan; computes ceiling height, rectangular/Shoelace floor area, wall area, and shelved wall area. | **"The model estimated it" is impossible**: uncalibrated scenes stay `0.0` / flagged to review. |
| **Local Pricing & FX** | OpenAI `web_search` / Gemini `GoogleSearch` / Tavily / Serper + Google Books + Frankfurter ECB | Retrieves local new replacement + condition-matched used market prices in the policyholder's currency; converts foreign hits via ECB rates (`converted: true`). | **Zero URL = Zero Price**: strips any amount lacking a verified citation URL; prices `> $150 USD eq.` route to `needs_appraisal`. |
| **Totals & Audit** | Pure Python (`packet.py`) | Sums monetary totals, `shelf_run_m`, `excluded_from_totals`, populates `review_queue`, runs outlier audit, exports JSON + RISD HTML/PDF. | 100% deterministic arithmetic; zero LLM involvement. |

## 3. Where Metric Scale Comes From (Priority Hierarchy)
1. **ArUco Fiducial (`DICT_4X4_50`, default 10×10 cm)** — sub-pixel 4-corner detection + perspective homography `H` (`px → cm`).
2. **Planar Reference Object (`credit_card` 8.56×5.398 cm, `a4_sheet` 21×29.7 cm, `us_letter` 21.59×27.94 cm)** — Canny + convexity-filtered quad fit + homography `H`.
3. **User-Stated / Standard Furniture Width** — spoken bookcase width (e.g. `"80 cm"` or `"IKEA Billy"`) matched against OpenCV upright boundaries.
4. **Catalog-Verified Book Trim Anchors** — median `(catalog_height_cm / spine_px_height)` across ≥1 resolved editions with MAD outlier rejection.

## 4. Where Prices Come From
1. **Local Retail & Used Storefronts via Gemini Google Search Grounding** (country-specific preferred domains: e.g., Bookshop/B&N/AbeBooks/ThriftBooks in US; Waterstones/Blackwell's/World of Books in GB; Amazon.in/Bookswagon/BookChor in IN), carrying exact `grounding_chunks[].web.uri` and UTC `retrieved_at`.
2. **Google Books API (`saleInfo` parameterized by `country`)** as secondary replacement source.
3. **ECB FX Conversion (`api.frankfurter.dev` / `open.er-api.com`)** when only foreign-market pricing exists (`converted: true`).
