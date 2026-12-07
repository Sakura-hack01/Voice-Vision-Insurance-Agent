# Library Contents Claim Agent — RISD Archival Edition

A live voice-and-vision insurance claim agent that guides a policyholder through a **single continuous camera sweep** of a home library and outputs an evidence-verified `claim_packet.json` alongside a **Rhode Island School of Design (RISD)** Swiss-grid HTML & PDF report.

---

## What Was Kept, Changed, and Thrown Away (vs. Reference Repo)

Started from [`Shubhamsaboo/awesome-llm-apps/voice_ai_agents/insurance_claim_live_agent_team`](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/voice_ai_agents/insurance_claim_live_agent_team):

| Area | Kept | Changed | Threw Away |
|---|---|---|---|
| **Live Voice & Barge-In** | Bidirectional FastAPI WebSocket + Gemini Live `NON_BLOCKING` tools (`START_OF_ACTIVITY_INTERRUPTS`), PCM16@16kHz in / PCM24kHz out, revision/lock concurrency guards. | Added live `CV QUALITY ALERT` steering (blur, pan speed, glare, darkness), voice mutation overrides (`set_locale`, `set_shelf_width_cm`, `mark_first_edition`, `exclude_shelf`, `confirm_print`), and automatic Live model fallback (`gemini-3.8-live` → `gemini-4-live` → `gemini-3.1-flash-live-preview`). | `avatar.js` / Vertex AI Cloud Avatar muxed video (added ADC dependency and distracted from rear-camera room capture). |
| **Camera Resolution & Evidence** | Server-owned frame persistence, immutable frozen bytes before async extraction, owner cookie hygiene. | Split stream resolution: `768px` frames @ 1 fps to Gemini Live for low latency + **1600px+ high-res keyframes** persisted on disk as `frames/frame_XXXX_tYYYs.jpg` (`frame_ref`). Added OpenCV frame quality metrics (`Laplacian`, `phaseCorrelate`, HSV glare). | Single `512px` downscaled camera stream (too low-resolution to read book spines). |
| **Domain Pipeline** | Split-labor hybrid principle (LLM extracts; Python validates and calculates). | Replaced FNOL claim triage with 5 modular, independently testable stages: `calibration.py`, `books.py`, `items.py`, `room_geometry.py`, `pricing.py`, plus `packet.py` + `run_independent_auditor`. | `policies.py`, `policy_directory.py` (mock auto/travel/health policies), and `draw_incident_sketch` (`gemini-3.1-flash-image` illustrations replaced by deterministic metric SVG floorplans). |
| **UI & Output Report** | 3-column studio layout & downloadable ZIP packet. | Redesigned into a **RISD Swiss-grid & darkroom template** (`#F7F6F2` rag paper, `#0B0B0C` ink, `#2454FF` cobalt, `#D93025` vermilion flags, tabular mono telemetry, live SVG floorplan, HTML + ReportLab PDF report). | Brown legal-pad/handwritten notebook CSS (`Caveat` / `Patrick Hand`) and Markdown-only packet output. |

---

## Quickstart (< 10 Minutes)

### 1. Prerequisites
- Python **3.11+** (tested on 3.13.6)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (`tesseract` in PATH or `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- Node.js **18+** (optional, for frontend JS VM tests)
- Any open-source local model (**Ollama** with zero API key), **Hugging Face** (`HF_TOKEN`), **Together** (`TOGETHER_API_KEY`), **Mistral** (`MISTRAL_API_KEY`), **Groq** (`GROQ_API_KEY`), or commercial keys (**OpenAI**, **OpenRouter**, **Anthropic**, **Gemini**)

### 2. Install & Configure
```bash
git clone <your-repo-url>
cd library-contents-claim-agent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and configure **one** provider below (`LLM_PROVIDER=auto` detects automatically):

| Provider | Key / Env Variable(s) | Live Voice & Vision Mode | Grounded Price Search |
|---|---|---|---|
| **Ollama (100% Local & Free)** | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen2.5vl:7b` (no key) | Browser Web Speech + `speechSynthesis` + local Vision | Keyless DuckDuckGo HTML / SearXNG (`SEARXNG_URL`) |
| **Hugging Face (Open Weights)** | `HF_TOKEN` (`Qwen/Qwen2.5-VL-7B-Instruct`) | Browser Web Speech + `speechSynthesis` + HF Router | Keyless DuckDuckGo HTML / SearXNG / Tavily |
| **Together AI / Mistral / vLLM** | `TOGETHER_API_KEY` / `MISTRAL_API_KEY` / `CUSTOM_BASE_URL` | Browser Web Speech + `speechSynthesis` + Open-Weight Vision | Keyless DuckDuckGo HTML / SearXNG / Tavily |
| **Groq (Open Weights)** | `GROQ_API_KEY` (`Llama-4-Scout` + Whisper) | Groq Whisper STT + Llama-4 Vision + browser TTS | Keyless DuckDuckGo HTML / Tavily / Serper |
| **OpenAI** | `OPENAI_API_KEY` | OpenAI Realtime (`gpt-realtime`) + `input_image` | OpenAI Responses `web_search` (`url_citation`) |
| **OpenRouter** | `OPENROUTER_API_KEY` | Browser Web Speech / Whisper + Multimodal Chat | OpenRouter `:online` web plugin |
| **Anthropic** | `ANTHROPIC_API_KEY` | Browser Web Speech + Claude Vision + browser TTS | Keyless DuckDuckGo HTML / Tavily / Serper |
| **Google Gemini** | `GOOGLE_API_KEY` | Gemini Live (`gemini-3.8-live` / `4-live`) | Gemini `GoogleSearch` Grounding |

Never commit `.env`.

### 3. Print or Display a Scale Reference (Recommended)
To anchor metric scale without guesswork, generate the 10×10 cm ArUco target:
```bash
python scripts/generate_aruco_sheet.py
```
Or simply place a standard **credit/ID card** (`8.56 × 5.398 cm`) or **A4 / US Letter sheet** against Shelf 1, or state a bookcase width by voice during the sweep (e.g., *"this bookcase is 80 centimeters wide"*).

### 4. Run the Live Web Studio
```bash
python -m uvicorn app.server:app --host 127.0.0.1 --port 4177 --reload
```
Open **[http://127.0.0.1:4177](http://127.0.0.1:4177)**.

> **Using on a Phone Camera over Wi-Fi:** Mobile browsers (`iOS Safari` / `Android Chrome`) block `getUserMedia()` on plain `http://192.168.x.x` LAN IPs. To run on your phone against your laptop server, set `ALLOW_LAN_CLIENTS=true` in `.env` and either expose port `4177` via an HTTPS tunnel (`cloudflared tunnel --url http://127.0.0.1:4177` or `ngrok http 4177`) or use Android Chrome `adb reverse tcp:4177 tcp:4177` (`http://localhost:4177`).

### 5. GitHub Pages Hosting (Works Directly in Browser + Optional Ollama/FastAPI Engine)
- Workflow [`.github/workflows/pages.yml`](.github/workflows/pages.yml) deploys the complete studio UI (`app/static/*`), `multi_country_10_books.json`, and `aruco_10cm.svg` to **`https://sakura-hack01.github.io/Voice-Vision-Insurance-Agent/`** on every push to `main`.
- **Works immediately on click in Browser Standalone Mode:** No local server is required to try or capture a sweep—live rear camera (`getUserMedia`), canvas CV blur/glare/pan telemetry, ArUco/card/shelf calibration, Web Speech voice input/output & barge-in interrupts, `Tesseract.js` upright spine OCR, Open Library catalog resolution, Google Books + ECB FX conversion, room floorplan SVG, ZIP/JSON/HTML export, and the Dossier 10-Book + Pass-Bar evaluator all run natively over HTTPS on GitHub Pages (with an interactive Demo Walkthrough loaded by default).
- **Optional full local/cloud upgrade:** Click **Engine / API** in the header to connect either your local **Python FastAPI server** (`http://127.0.0.1:4177` for DuckDuckGo/AbeBooks/World of Books JSON-LD retail & used pricing, OpenCV, and ReportLab PDF), **Direct Ollama** (`http://127.0.0.1:11434`, `OLLAMA_ORIGINS=*`, `qwen2.5vl:7b`), or a personal OpenAI/Gemini/OpenRouter/Groq key (`sessionStorage` only).

---

## CLI Tools & Deliverables

### Replay & Evaluate a Recorded Sweep Video or Frame Folder
```bash
python -m app.cli evaluate \
  --input path/to/sweep_video.mp4 \
  --country US --currency USD \
  --output-dir data/my_sweep_packet \
  --ground-truth path/to/ground_truth.json
```

### Multi-Country 10-Book Valuation Comparison
Demonstrates locale portability (same 10 books priced in `US/USD` and `GB/GBP`):
```bash
python scripts/run_multicountry_demo.py
```
Writes `docs/MULTI_COUNTRY_COMPARISON.md` and `docs/multi_country_10_books.json`.

### Run Automated Test Suites
```bash
pytest -v
node tests/client-regressions.cjs
```

---

## Project Structure & Deliverables
- [`app/calibration.py`](app/calibration.py) — ArUco homography, A4/Letter/Card contour calibration, stated shelf width, and ISBN trim anchor scale.
- [`app/frame_quality.py`](app/frame_quality.py) — Real-time Laplacian focus, HSV glare, brightness, and `phaseCorrelate` pan-speed detector.
- [`app/books.py`](app/books.py) — Shelf segmentation, rotated upright crop enhancement, Tesseract OCR + VLM verification strip, Open Library + Google Books resolution, strict abstention, and cross-frame deduplication.
- [`app/items.py`](app/items.py) — Non-book contents detection, calibrated metric sizing, and default `needs_appraisal` gating for portraits/artwork.
- [`app/room_geometry.py`](app/room_geometry.py) — Single-sweep vertical cross-ratio height, panoramic/IMU wall widths, rectangular & L-shape/polygon Shoelace floor area, shelved wall area, and RISD SVG floorplan generator.
- [`app/pricing.py`](app/pricing.py) — Country-parameterized Google Books + Gemini Google Search grounded retail/used pricing + Frankfurter/ExchangeRate FX conversion with strict URL/timestamp guards.
- [`app/packet.py`](app/packet.py) — Deterministic totals calculation, independent auditor pass, `claim_packet.json`, and RISD HTML + ReportLab PDF report exporters.
- [`docs/ARCHITECTURE_NOTE.md`](docs/ARCHITECTURE_NOTE.md) — 1-page architecture, scale, and pricing provenance note.
- [`docs/FAILURE_LOG.md`](docs/FAILURE_LOG.md) — Root-cause failure log, latency, and sweep cost breakdown.
- [`docs/GROUND_TRUTH_TEMPLATE.csv`](docs/GROUND_TRUTH_TEMPLATE.csv) — Ground-truth measurement sheet aligned to all 8 pass bars.
