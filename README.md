# ViralClipper Studio v3 Pro

> **End-to-End AI Short-Form Video Engineering Studio** — Turns multi-hour livestreams and long-form VODs into 60fps `1080×1920` vertical shorts using Two-Stage Gemini Multimodal AI, OpenCV YuNet Computer-Vision Scene Framing, GPU `faster-whisper` Karaoke Subtitles, and NVIDIA `h264_nvenc` Hardware Encoding.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Desktop%20Studio-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20Face%20CV-5C3EE8?logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-NVENC%2060fps-007808?logo=ffmpeg&logoColor=white)
![Gemini](https://img.shields.io/badge/Google%20GenAI-Multimodal%20Critic-4285F4?logo=googlegemini&logoColor=white)

---

## Architecture Pipeline

```mermaid
flowchart TD
    URL["Input Video / Stream URL"] --> INGEST["1. Multi-Signal Ingest (src/ingest.py)"]
    INGEST --> META["yt-dlp Metadata + YouTube Heatmap"]
    INGEST --> TRANS{"English VTT Available?"}
    TRANS -->|Yes| PARSE["VTT Cue Compaction & Excitement Radar"]
    TRANS -->|No| WHISPER["GPU faster-whisper + Audio RMS / Chat Spikes"]

    META --> S1["2. Stage 1 Hunter (src/analyzer.py)"]
    PARSE --> S1
    WHISPER --> S1
    S1 -->|"Full-Stream Chunks + Hotspots"| PREVIEW["Lightweight 360p 15fps Preview Clips"]
    PREVIEW --> S2["3. Stage 2 Multimodal Critic (Video + Audio)"]
    S2 -->|"100-Pt Rubric + Hook Surgery + Hook Banner"| RANK["Ranked Clip Selection (Auto Quota 2-15)"]

    RANK --> CV["4. Universal CV Scene Engine (src/renderer.py)"]
    CV --> YUNET["OpenCV YuNet + 6x6 Grid & Proximity Clustering"]
    YUNET --> MODES{"Shot Framing Classifier"}
    MODES -->|"gaming_cam"| GC["Split Facecam / Fullcam / Gameplay Shot Switcher"]
    MODES -->|"podcast"| POD["2-Host Split or Smooth Speaker Pan"]
    MODES -->|"normal"| NORM["Dynamic Subject Tracking or Blur-Fill"]

    GC --> EDIT["5. Pro Vertical Editor & GPU Encode"]
    POD --> EDIT
    NORM --> EDIT
    EDIT -->|"RMS Jump Cuts + ASS Karaoke + SFX + -14 LUFS + NVENC"| OUT["Exported 1080x1920 60fps MP4 + Metadata JSON"]

    OUT --> STUDIO["Desktop Studio UI (src/app.py & src/ui/)"]
    OUT --> AZURE["Azure VM Peak-Time Sync & Uploader (src/sync.py & azure/)"]
```

---

## Key Capabilities

### 1. Multi-Signal Ingestion & GPU Transcript Fallback ([`src/ingest.py`](src/ingest.py))
- Downloads English VTT subtitles cleanly across multi-dub tracks (`en`, `en-orig`, `en-US`, `en-GB`) while tolerating partial rate limits.
- When captions are absent, falls back cleanly to **CUDA `faster-whisper`** (`float16`, with automatic runtime preloading of CUDA 12 `libcublas` + `libcudnn` 9 libraries and graceful `CPU int8` fallback), combined with FFmpeg RMS audio excitement scanning and live-chat density bucketing.
- Scores compacted transcript windows alongside YouTube `heatmap` peaks to surface high-energy candidate regions.

### 2. Two-Stage Multimodal AI Viral Discovery ([`src/analyzer.py`](src/analyzer.py))
- **Duration-Scaled Quota:** Automatically targets `2` to `15` clips scaled cleanly to stream length (up to `5h+` VODs), with optional `--max-clips` override.
- **Stage 1 (Full-Stream Hunter):** Scans 100% of compacted transcript chunks + top multi-signal hotspots using `gemini-3.5-flash-lite` (with automatic tier fallback) and snaps boundaries to clean VTT cues.
- **Stage 2 (Video + Audio Multimodal Critic):** Downloads compact `360p` `15fps` MP4 previews and evaluates real visual expressions, gameplay action, voice pacing, and punchlines via Gemini Multimodal (`gemini-3.8-flash` tier fallback), grading a **100-point rubric**:
  - `Hook (30)` + `Energy (25)` + `Standalone Clarity (20)` + `Payoff (15)` + `Visual Clarity (10)`
- Performs exact start/end hook surgery and generates **Dual-Channel Hook Banners** and `power_words` metadata.

### 3. Universal Computer-Vision Scene Detection & Adaptive Framing ([`src/renderer.py`](src/renderer.py))
- Runs **OpenCV YuNet** (`models/face_detection_yunet_2023mar.onnx`) with dark-corner CLAHE brightness boosting so dim/RGB-lit webcams are never missed.
- Uses **6×6 spatial grid + proximity clustering**, static webcam border edge contrast analysis (`detect_static_webcam_border`), and PiP corner pixel activity verification (`_verify_pip_box_active`) to eliminate false webcam splits on moving gameplay characters or HUD elements.
- Switches frame geometry per-shot (`plan_gaming_shots`) cleanly across 3 modes:
  - **`gaming_cam`**: `split_facecam` (`1080×760` cam + `1080×1156` gameplay), full-screen talking `fullcam` smooth pan, or `gameplay_only` vertical framing.
  - **`podcast`**: Symmetric 2-host split (`1080×958` stacked) or single-speaker dynamic horizontal pan.
  - **`normal`**: Centered subject tracking or `blur_fill` vertical showcase.

### 4. GPU-Accelerated Pro Editor & Audio Mastering ([`src/renderer.py`](src/renderer.py), [`src/sfx.py`](src/sfx.py))
- **Energy-Aware Jump Cuts (`plan_jump_cuts`):** Trims dead-air gaps while automatically preserving high-RMS laughs/screams and montage sections (`>45%` gap-fill fallback).
- **Karaoke ASS Captions (`generate_ass_subtitles`):** Extracts word-level Whisper timings remapped across jump cuts (`remap_words_to_cuts`), burns bold highlighted active words (`&H0000EAFF&` / `power_words` green `&H0066FF00&` styling), and optionally prepends a `0.9s` climax **Flash Hook** (`--flash-hook`).
- **SFX & Broadcast Audio:** Generates clean royalty-free WAV effects locally (`whoosh.wav`, `pop.wav`, `riser.wav`), mixes them at audio peaks, and masters final audio to `-14 LUFS` (`loudnorm=I=-14:TP=-1.0:LRA=7`).
- **NVENC Hardware Encode:** Decodes and encodes at **`1080×1920` `60fps`** (`h264_nvenc` + `-hwaccel cuda`, with clean CPU `libx264` fallback).

### 5. Desktop Studio Web App & API ([`src/app.py`](src/app.py), [`src/ui/`](src/ui))
- Launches an interactive FastAPI web/Chrome-app desktop interface (`launch_studio.sh` or `python -m src.app`) featuring:
  - Live **GPU / VRAM / RAM / Disk / API Key telemetry** bar
  - **YouTube Heatmap + Ranked Marker Timeline**
  - Editable **Hook Banners**, **Timestamps**, **Framing Overrides** (`auto`, `split_facecam`, `fullcam`, `gameplay_only`), and **360p pre-render previewing**
  - **Shorts Library** with 9:16 phone previewer, safe-zone overlay toggle, metadata editor, and single-clip background re-rendering (`POST /api/clips/rerender`)

### 6. Azure VM Peak-Time Auto-Publisher Bridge ([`src/sync.py`](src/sync.py), [`azure/`](azure/README.md))
- Pushes ready `.mp4` + `.json` pairs via `rsync`/`scp` to a lightweight Azure Linux VM queue (`python -m src.sync --dry-run` supported) for scheduled US/UK peak-time publishing via `azure/uploader.py` (`azure/setup_cron.sh`). See [`azure/README.md`](azure/README.md) for OAuth and VM cron setup.

---

## Project Structure

```text
viral-clipper/
├── src/
│   ├── ingest.py          # yt-dlp metadata/heatmap/VTT, Whisper CUDA fallback, excitement radar
│   ├── analyzer.py        # Two-stage Gemini discovery (text + 360p multimodal critic)
│   ├── renderer.py        # YuNet CV framing, jump cuts, karaoke ASS captions, SFX, NVENC render
│   ├── main.py            # Batch CLI pipeline & resume-safe batch_summary persistence
│   ├── app.py             # FastAPI Desktop Studio backend & REST endpoints
│   ├── sfx.py             # Procedural royalty-free WAV SFX generator (whoosh, pop, riser)
│   ├── sync.py            # Laptop -> Azure VM rsync/scp output bridge
│   └── ui/                # Desktop Studio frontend (index.html, app.js, styles.css)
├── azure/                 # Lightweight VM YouTube/Instagram scheduled uploader & cron setup
├── models/                # OpenCV YuNet ONNX face detector (face_detection_yunet_2023mar.onnx)
├── assets/sfx/            # Local WAV transition sound effects
├── test_renderer.py       # Offline & API regression suite (framing, subtitles, CV, FastAPI)
├── launch_studio.sh       # Desktop Studio launcher script
├── requirements.txt       # Python dependencies
└── .env.example           # Template for API keys and cloud config
```

---

## Setup & Usage

### Prerequisites
- **Python 3.10+** (tested with Python 3.11)
- **FFmpeg** installed on `PATH` (with NVIDIA CUDA / `h264_nvenc` recommended, `libx264` supported as fallback)
- **yt-dlp** (`yt-dlp` on `PATH`) + **Node.js** (used by `yt-dlp` JS runtime for YouTube extraction)
- **Google Gemini API Key** (`GEMINI_API_KEY`)

### 1. Installation & Environment Config
```bash
git clone https://github.com/ChaminduSandeepa8/viral-clipper.git
cd viral-clipper

pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY (plus optional Azure / YouTube OAuth settings)
```

> **Security Note:** `.env`, `work/`, `output/`, `azure/client_secrets.json`, and `azure/youtube_token.json` are excluded by `.gitignore` so credentials and media artifacts stay strictly local.

### 2. Run Desktop Studio UI
```bash
python -m src.app
# Or headless server mode without opening a desktop window:
python -m src.app --no-browser --port 8765
```
*(Or run `./launch_studio.sh` if using the preconfigured local environment.)*

### 3. Run via CLI Pipeline
```bash
# Auto-discover viral clips, review with Multimodal Critic, and batch render 1080x1920 60fps MP4s
python -m src.main --url "https://www.youtube.com/watch?v=VIDEO_ID" --category gaming_cam --batch

# Optional flags:
#   --category {gaming_cam,podcast,normal}   Force layout category
#   --max-clips N                            Override duration-scaled quota (default: auto 2-15)
#   --flash-hook                             Prepend 0.9s climax teaser at 0.0s
#   --no-multimodal                          Skip Stage 2 360p Critic (transcript-only fast pass)
#   --no-jump-cuts / --no-sfx                Disable dead-air trimming or SFX mixing
#   --resume-dir output/<batch_folder>       Resume interrupted batch renders
#   --push-azure                             Sync rendered outputs to Azure VM queue
```

---

## Verification & Regression Tests

Run the regression suite to validate timestamp parsing, framing geometry (`gaming_cam` / `podcast` / `normal`), jump-cut alignment, ASS subtitle generation, SFX generation, Azure dry-run payload formatting, Whisper fallback helpers, Desktop Studio FastAPI endpoints, and CV edge-case handling:

```bash
python test_renderer.py
```

Frontend syntax check:

```bash
node --check src/ui/app.js
```
