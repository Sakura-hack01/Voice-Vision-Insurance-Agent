# Library Contents Claim Agent — RISD Archival Edition

**Live Browser Studio (GitHub Pages):** **[https://sakura-hack01.github.io/Voice-Vision-Insurance-Agent/](https://sakura-hack01.github.io/Voice-Vision-Insurance-Agent/)**  
**Repository:** **[https://github.com/Sakura-hack01/Voice-Vision-Insurance-Agent](https://github.com/Sakura-hack01/Voice-Vision-Insurance-Agent)**

A live voice-and-vision insurance claim agent that guides a policyholder through a **single continuous camera sweep** of a home library and outputs an evidence-verified `claim_packet.json` alongside a **Rhode Island School of Design (RISD)** Swiss-grid editorial HTML & PDF report.

---

## Key Capabilities & RISD Design Language

- **RISD Swiss-Grid & Darkroom Template:** Warm archival rag paper (`#F7F6F2`), gallery cards (`#FFFFFF`), darkroom capture console (`#141518` / `#1C1E22`), India ink (`#0B0B0C`), Cobalt (`#2454FF`), Vermilion (`#D93025`) review flags, and Verdigris (`#137333`) verified status badges paired with `Newsreader`, `Inter`, and tabular `IBM Plex Mono` (`app/static/*`, `app/packet.py`, `risd-mark.svg`).
- **Dual-Orientation Book Spine Metrology (Shelves & Flat Stacks):** Detects both vertical shelf rows and **horizontally stacked books without a shelf** (`horizontal_stack`), running padded, zoomed, normal + color-inverted OCR with Open Library & Google Books resolution and strict abstention (`unidentified`, blank title when unreadable — zero title guessing).
- **4-Tier Deterministic Metric Scale:** (1) `DICT_4X4_50` 10×10 cm ArUco marker homography, (2) standard credit/ID card or A4/Letter sheet quad ratio, (3) user-stated bookcase width / preset (`"80 cm"`, `"IKEA Billy"`), and (4) catalog ISBN physical trim anchor.
- **Anti-Hallucination Grounded Pricing & FX:** Enforces **`Zero URL = Zero Price`**. Combines OpenAI/Gemini/OpenRouter/DuckDuckGo/SearXNG search with keyless `schema.org` JSON-LD bookstore retrieval (**World of Books** & **AbeBooks US/UK**), Google Books Store prices, and **Frankfurter ECB FX (`api.frankfurter.dev`)** conversion (`converted: true`). Code calculates every total; rare/pre-1965/>$150 items and portraits/artwork route to `needs_appraisal` unless the claimant confirms `"print"`.
- **Single-Sweep Room Surface Area:** Groups walls via IMU yaw or visual pan deltas, estimates height via projective bounds, handles rectangular and polygonal/L-shaped rooms via Shoelace area, reports wall & shelved wall area (`m²` and `ft²`), and renders a live RISD SVG floorplan.
- **Stretch Goals Built In:** Live RISD SVG floorplan sketch, per-book spine `condition_grade` passed to used pricing, and a deterministic second-pass checker (`run_independent_auditor`).

---

## What Was Kept, Changed, and Thrown Away (vs. Reference Repo)

Started from [`Shubhamsaboo/awesome-llm-apps/voice_ai_agents/insurance_claim_live_agent_team`](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/voice_ai_agents/insurance_claim_live_agent_team):

| Area | Kept | Changed | Threw Away |
|---|---|---|---|
| **Live Voice & Barge-In** | Bidirectional FastAPI WebSocket + Gemini Live `NON_BLOCKING` tools (`START_OF_ACTIVITY_INTERRUPTS`), PCM16@16kHz in / PCM24kHz out, revision/lock concurrency guards. | Added live `CV QUALITY ALERT` steering (blur, pan speed, glare, darkness), voice mutation overrides (`set_locale`, `set_shelf_width_cm`, `mark_first_edition`, `exclude_shelf`, `confirm_print`), and multi-provider transports (Ollama, Hugging Face, Groq, OpenAI Realtime, OpenRouter, Anthropic, Gemini, browser Web Speech). | `avatar.js` / Vertex AI Cloud Avatar muxed video (added ADC dependency and distracted from rear-camera room capture). |
| **Camera Resolution & Evidence** | Server-owned frame persistence, immutable frozen bytes before async extraction, owner cookie / `X-Sweep-Owner` header hygiene. | Split stream resolution (`768px` live @ 1 fps + **1600px+ keyframes** saved as `frames/frame_XXXX_tYYYs.jpg`) plus client-side Browser Standalone canvas CV, stacked-book detector, and `.mp4`/photo upload testing. | Single `512px` downscaled camera stream (too low-resolution to read book spines). |
| **Domain Pipeline** | Split-labor hybrid principle (LLM extracts; Python validates and calculates). | Replaced FNOL claim triage with 5 modular, independently testable stages: `calibration.py`, `books.py`, `items.py`, `room_geometry.py`, `pricing.py`, plus `packet.py` + `run_independent_auditor`. | `policies.py`, `policy_directory.py` (mock auto/travel/health policies), and `draw_incident_sketch` (`gemini-3.1-flash-image` illustrations replaced by deterministic metric SVG floorplans). |
| **UI & Output Report** | 3-column studio layout & downloadable ZIP packet. | Redesigned into a **RISD Swiss-grid & darkroom template** (`#F7F6F2` rag paper, `#0B0B0C` ink, `#2454FF` cobalt, `#D93025` vermilion flags, tabular mono telemetry, live SVG floorplan, HTML + ReportLab PDF + browser ZIP export, plus Dossier & Pass-Bar Evaluator tab). | Brown legal-pad/handwritten notebook CSS (`Caveat` / `Patrick Hand`) and Markdown-only packet output. |

---

## Quickstart (< 10 Minutes)

### 1. Instant Browser Standalone Demo (Zero Setup)
Open **[https://sakura-hack01.github.io/Voice-Vision-Insurance-Agent/](https://sakura-hack01.github.io/Voice-Vision-Insurance-Agent/)** in **Google Chrome** or **Microsoft Edge**:
- **Interactive Walkthrough** loads immediately with sample JPEG evidence frames, live FX currency switching (`US`, `GB`, `IN`, `CA`, `AU`, `DE`), `Export JSON`, `Export ZIP` (real binary `.zip` with saved JPEGs), `RISD Report`, and the **Dossier & 10-Book Valuation** + **8 Pass-Bar Scorer** tab.
- Click **Start Camera**, **Start Voice**, or **Upload Clip/Imgs** (supports `.mp4`/`.jpg`/`.png`) to scan real shelves or horizontally stacked books directly in the browser using `<canvas>` CV telemetry, `DICT_4X4_50` ArUco calibration, `Tesseract.js` v5 OCR, Open Library resolution, Google Books API, and Frankfurter ECB FX.
- Click **Engine / API** in the header anytime to switch between **Browser Standalone**, **Python FastAPI Backend**, **Direct Local Ollama** (`OLLAMA_ORIGINS=*`), or a session-only personal API key.

### 2. Full Local Backend Setup (Recommended for Recorded Physical Sweeps)
**Prerequisites:**
- Python **3.11+** (tested on `3.13.6`)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (`tesseract` in `PATH` or `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- Node.js **18+** (for frontend VM regression tests)
- One inference provider: local **Ollama** (zero API key), **Hugging Face** (`HF_TOKEN`), **Together** (`TOGETHER_API_KEY`), **Mistral** (`MISTRAL_API_KEY`), **Groq** (`GROQ_API_KEY`), or commercial keys (**OpenAI**, **OpenRouter**, **Anthropic**, **Gemini**).

```bash
git clone https://github.com/Sakura-hack01/Voice-Vision-Insurance-Agent.git
cd Voice-Vision-Insurance-Agent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` (`LLM_PROVIDER=auto` detects keys automatically; never commit `.env`):

| Provider | Key / Env Variable(s) | Live Voice & Vision Mode | Grounded Price Search |
|---|---|---|---|
| **Ollama (100% Local & Free)** | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5vl:7b` (no key) | Browser Web Speech + `speechSynthesis` + local Vision | World of Books / AbeBooks JSON-LD + DuckDuckGo / SearXNG |
| **Hugging Face (Open Weights)** | `HF_TOKEN` (`Qwen/Qwen2.5-VL-7B-Instruct`) | Browser Web Speech + `speechSynthesis` + HF Router | Keyless JSON-LD + DuckDuckGo / SearXNG / Tavily |
| **Together AI / Mistral / vLLM** | `TOGETHER_API_KEY` / `MISTRAL_API_KEY` / `CUSTOM_BASE_URL` | Browser Web Speech + `speechSynthesis` + Open-Weight Vision | Keyless JSON-LD + DuckDuckGo / SearXNG / Tavily |
| **Groq (Open Weights)** | `GROQ_API_KEY` (`Llama-4-Scout` + Whisper) | Groq Whisper STT + Llama-4 Vision + browser TTS | Keyless JSON-LD + DuckDuckGo / Tavily / Serper |
| **OpenAI** | `OPENAI_API_KEY` | OpenAI Realtime (`gpt-realtime`) + `input_image` | OpenAI Responses `web_search` (`url_citation`) |
| **OpenRouter** | `OPENROUTER_API_KEY` | Browser Web Speech / Whisper + Multimodal Chat | OpenRouter `:online` web plugin |
| **Anthropic** | `ANTHROPIC_API_KEY` | Browser Web Speech + Claude Vision + browser TTS | Keyless JSON-LD + DuckDuckGo / Tavily / Serper |
| **Google Gemini** | `GOOGLE_API_KEY` | Gemini Live (`gemini-3.8-live` / `4-live`) | Gemini `GoogleSearch` Grounding |

If using **Ollama**, install Ollama, pull the vision model, and start the daemon before launching the studio:
```bash
ollama pull qwen2.5vl:7b
ollama serve
```

### 3. Print or Display a Metric Scale Reference (Recommended)
Generate a 10×10 cm `DICT_4X4_50` ArUco target:
```bash
python scripts/generate_aruco_sheet.py
```
Outputs `data/calibration/aruco_id0_10cm.png` and `aruco_id0_10cm_A4.pdf` (also available via the **Calibration Target** modal). Alternatively, place a credit/ID card (`8.56 × 5.398 cm`), an A4/Letter sheet, or state your bookcase width by voice (`"this bookcase is 80 centimeters wide"`).

### 4. Run the Live Web Studio
```bash
python -m uvicorn app.server:app --host 127.0.0.1 --port 4177 --reload
```
Open **[http://127.0.0.1:4177](http://127.0.0.1:4177)** (or open the GitHub Pages URL and select **Python FastAPI Backend** under **Engine / API**).

> **Using on a Phone Camera over Wi-Fi:** Mobile browsers (`iOS Safari` / `Android Chrome`) require HTTPS for `getUserMedia()` on non-localhost hosts. Either open `https://sakura-hack01.github.io/Voice-Vision-Insurance-Agent/` and point **Engine / API** to an HTTPS tunnel (`cloudflared tunnel --url http://127.0.0.1:4177` with `ALLOW_LAN_CLIENTS=true`), or use Android USB debugging `adb reverse tcp:4177 tcp:4177` (`http://localhost:4177`).

> **Webcam Testing Tip:** Built-in laptop webcams are often 720p fixed-focus; hold books `~0.5–0.8 m` from the lens under even lighting until `SHARPNESS (LAP)` reads `OK`, or test crisp phone photos/videos via **Upload Clip/Imgs**.

---

## CLI Tools, Tests & Physical Ground-Truth Evaluation

### Replay & Score a Recorded Video or Frame Folder
```bash
python -m app.cli evaluate \
  --input path/to/sweep_video.mp4 \
  --country US --currency USD \
  --output-dir data/my_sweep_packet \
  --ground-truth path/to/ground_truth.json
```

### Multi-Country 10-Book Valuation Comparison
Fetches live prices for the same 10 books across `US (USD)` and `GB (GBP)` and writes [`docs/MULTI_COUNTRY_COMPARISON.md`](docs/MULTI_COUNTRY_COMPARISON.md) + [`docs/multi_country_10_books.json`](docs/multi_country_10_books.json):
```bash
python scripts/run_multicountry_demo.py
```

### Run Automated Test Suites
```bash
pytest -v                       # 26 backend, metrology, pricing & API tests
node tests/client-regressions.cjs  # Browser UI, standalone engine, ZIP & scorer VM tests
```

---

## Project Structure & Deliverables

- [`app/static/index.html`](app/static/index.html), [`app/static/styles.css`](app/static/styles.css), [`app/static/app.js`](app/static/app.js), [`app/static/browser_engine.js`](app/static/browser_engine.js) — Dual-mode RISD studio UI, standalone browser CV/OCR/FX/ZIP engine, dossier viewer, and ground-truth pass-bar scorer.
- [`app/server.py`](app/server.py), [`app/agent_orchestrator.py`](app/agent_orchestrator.py), [`app/live_transports.py`](app/live_transports.py), [`app/llm_provider.py`](app/llm_provider.py) — FastAPI WebSocket/REST server (`X-Sweep-Owner` + `*.github.io` CORS), live steering orchestration, and multi-provider adapters.
- [`app/calibration.py`](app/calibration.py) — ArUco `DICT_4X4_50` homography & SVG generator, A4/Letter/Card quad calibration, stated shelf width, and ISBN trim anchor scale.
- [`app/frame_quality.py`](app/frame_quality.py) — Real-time Laplacian focus, HSV glare, brightness, and `phaseCorrelate` pan-speed detector.
- [`app/books.py`](app/books.py) — Shelf/stack segmentation, rotated upright crop enhancement, Tesseract OCR + VLM verification strip, Open Library + Google Books resolution, strict abstention, condition grading, and deduplication.
- [`app/items.py`](app/items.py) — Non-book contents detection, calibrated metric sizing, and default `needs_appraisal` gating for portraits/artwork.
- [`app/room_geometry.py`](app/room_geometry.py) — Single-sweep vertical cross-ratio height, panoramic/IMU wall grouping, rectangular & L-shape/polygon Shoelace floor area, shelved wall area, and RISD SVG floorplan generator.
- [`app/pricing.py`](app/pricing.py) — Country-parameterized web search, World of Books / AbeBooks JSON-LD retrieval, Google Books Store API, and Frankfurter ECB / ExchangeRate FX conversion with strict URL/timestamp guards.
- [`app/packet.py`](app/packet.py) — Deterministic totals calculation, independent auditor pass (`run_independent_auditor`), `claim_packet.json`, and RISD HTML + ReportLab PDF exporters.
- [`docs/ARCHITECTURE_NOTE.md`](docs/ARCHITECTURE_NOTE.md) — 1-page architecture diagram, scale hierarchy, and pricing provenance note.
- [`docs/FAILURE_LOG.md`](docs/FAILURE_LOG.md) — Engineering failure log, stage latency, and sweep cost breakdown (populate live-run section after recording your physical room).
- [`docs/MULTI_COUNTRY_COMPARISON.md`](docs/MULTI_COUNTRY_COMPARISON.md) — Live 10-book valuation across US (USD) and GB (GBP).
- [`docs/GROUND_TRUTH_TEMPLATE.csv`](docs/GROUND_TRUTH_TEMPLATE.csv) & [`scripts/score_ground_truth.py`](scripts/score_ground_truth.py) — Physical room ground-truth sheet and 8 pass-bar evaluator.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) & [`.github/workflows/pages.yml`](.github/workflows/pages.yml) — Automated CI test suite and GitHub Pages static deployment.

---

## Recording Your Physical Submission Sweep

1. **Collect physical ground truth first:** Tape-measure one enclosed room (`≥ 60` books across `≥ 2` shelves + `≥ 8` non-book items), hand-read all legible titles, measure 20 spines, and check 15 prices into a copy of `docs/GROUND_TRUTH_TEMPLATE.csv`.
2. **Capture one unedited take (`≤ 6 min`):** Start the live studio with a scale reference in frame, walk the shelves/stacks and room walls while responding to agent prompts, and finalize the packet.
3. **Export & document failures:** Save the generated `claim_packet.json`, HTML/PDF report, and `frames/*.jpg`, run `scripts/score_ground_truth.py` against all 8 pass bars, and fill in your sweep's 3 worst errors inside `docs/FAILURE_LOG.md`.
