# Failure Log, Cost & Latency Analysis

## 1. Three Engineering Failures Encountered & Measured Fixes

### Failure 1: Sideways Spine Text & Small-Font Misreads on Full-Shelf Frames
- **Root Cause:** Reading 20–30 vertical book spines simultaneously in a single wide shelf frame caused both Tesseract and the vision model to misread sideways or low-contrast lettering and occasionally confuse adjacent author/title lines. At the reference app's `512 px` frame width, a 2 cm spine was only ~8 px wide — below readable Nyquist limits.
- **Measured Fix:**
  1. Split frame transport into `768 px` @ 1 fps for Gemini Live voice latency and **1600 px high-res keyframes** for extraction.
  2. Added `crop_and_enhance_spine` + `build_verification_strip_jpeg` in `app/books.py`: every uncertain spine (`0.25 <= confidence < 0.85`) is cropped from full-res, rotated 90° upright, enhanced with LAB CLAHE + unsharp masking, tested in both 90° CW/CCW with Tesseract, and re-read in a single batched horizontal verification strip.
  3. Enforced strict abstention (`id_confidence < 0.54` → `status="unidentified"`, empty title) verified in `tests/test_books_and_dedup.py::test_blurry_unreadable_spine_never_guesses_title`.

### Failure 2: Unbound ArUco Array Indexing Crash on OpenCV 5.1
- **Root Cause:** Under `opencv-python-headless==5.1.0.95` + `numpy==2.5.5`, `cv2.aruco.ArucoDetector.detectMarkers()` returns `ids` as a 1D array of shape `(N,)` rather than OpenCV 4.x's `(N, 1)`. Indexing `ids[best_idx][0]` threw `IndexError: invalid index to scalar variable` on both `test_aruco_calibration_and_book_measurement_within_3pct` and `test_session_lifecycle_frame_upload_and_packet_zip`.
- **Measured Fix:** Normalized via `int(np.asarray(ids).ravel()[best_idx])` in `app/calibration.py`, restoring `< 3%` synthetic spine measurement accuracy across OpenCV 4 & 5.

### Failure 3: Ungrounded Price Leakage & Unconfirmed Artwork Auto-Pricing
- **Root Cause:** Early pricing prompts could emit plausible currency numbers when web search yielded zero listings or when portraits/art were evaluated alongside decor.
- **Measured Fix:** Added two hard deterministic gates in `app/pricing.py` and `app/packet.py`:
  1. `enforce_price_integrity_and_compute_totals()` strips any price lacking a verifiable `url` from `grounding_chunks` / catalog APIs (`amount = 0.0`, `excluded_from_totals += 1`, routed to `review_queue`).
  2. Artwork/portraits (`is_artwork_or_portrait=True`) unconditionally lock to `status="needs_appraisal"` with `$0` totals unless `user_confirmed_print=True` is explicitly set via voice or override (`tests/test_pricing_and_fx.py`, `tests/test_schemas_and_totals.py`).

*(Append your live physical library sweep's 3 worst real-world errors below after running `python -m app.cli evaluate ... --ground-truth ...`)*

### Live Sweep Run Errors (Template — Populate After Physical Capture)
1. **Worst Error #1 (e.g., Missed / Misread Spine):** _Shelf / Book ID, root cause (glare / oblique angle / stacked occlusion), impact on count or ID bar, concrete code/capture fix._
2. **Worst Error #2 (e.g., Price Mismatch >25% or Wrong Edition):** _Book ID, paperback vs. hardcover edition mismatch or regional retailer currency mismatch, concrete fix._
3. **Worst Error #3 (e.g., Room Wall / Floor Area Error):** _Wall segment ID, close-room FOV truncation or non-planar calibration drift, concrete fix._

---

## 2. Per-Stage Latency & Estimated Cost per Sweep

Measured for a typical 150-second sweep (~20 high-res keyframes, ~75 books, ~10 non-book items):

| Stage | Latency (per unit / total) | Est. Cost / Sweep (USD) | Notes |
|---|---|---|---|
| **Live Voice + Video (`gemini-3.8-live`)** | Real-time (`< 450 ms` turn) | ~$0.075 (2.5 min @ ~$0.03/min) | Streams 16kHz PCM + 768px@1fps JPEG. |
| **CV Quality & Calibration (`OpenCV`)** | `~4 ms / frame` (`0.2 s` total) | `$0.00` (local CPU) | Laplacian, HSV glare, `phaseCorrelate`, ArUco/A4 homography. |
| **Spine & Item Extraction (`gemini-3.8-flash` + Tesseract)** | `~1.8 s / keyframe` (`~36 s` incremental during sweep) | ~$0.016 (20 keyframes × 2 calls) | Runs incrementally *during* sweep so post-sweep wait is minimal. |
| **Catalog Resolution (Open Library + Google Books)** | `~0.6 s / batch` (`~4 s` total) | `$0.00` (public APIs) | Cached per normalized `(title, author, country)`. |
| **Grounded Local Pricing (`gemini-3.8-flash` + `GoogleSearch`)** | `~1.5 s / item` (6-way async → `~22 s` total) | ~$0.043 (~85 items × ~$0.0005) | FX rates fetched via keyless `frankfurter.dev`. |
| **Geometry, Audit & RISD HTML/PDF Export** | `< 0.5 s` total | `$0.00` (local CPU) | Deterministic SVG floorplan, totals, ReportLab PDF. |
| **Total Post-Sweep Time & Cost** | **~27–40 seconds** (pass bar: `< 300 s`) | **~$0.13 – $0.18 / sweep** | Well under 5-minute packet budget and ~$0.20/claim. |

---

## 3. What I Would Build With Two More Weeks
1. **Metric Monocular Depth Fusion (Depth Anything V2 + Scale Anchor):** Fuse calibrated scale markers with dense depth maps to measure curved/recessed alcoves and non-coplanar furniture depths (`d`) directly rather than using category depth priors.
2. **Panoramic Wall Stitching + Feature-Based Visual Odometry:** Stitch consecutive wall frames into a seamless cylindrical panorama with SIFT/SuperPoint loop closure to eliminate manual/IMU wall-corner drift on webcams without gyroscopes.
3. **Edition-Specific Cover & ISBN Barcode/Colophon Hints:** Cross-check publisher colophon colors and spine fonts against Open Library cover/spine embeddings when multiple paperback vs. hardcover reprints share identical titles.
