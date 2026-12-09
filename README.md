---
title: VoxScribe Multilingual STT
emoji: 🎙️
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 8000
pinned: false
---

# VoxScribe — Real-Time Multilingual Speech-to-Text & TTS Studio

A full-stack, real-time multilingual **Speech-to-Text (STT)** web application supporting **Hindi + English code-switching (Hinglish)** and 90+ languages using a **self-deployed open-source Whisper model (`faster-whisper`)** over WebSockets, paired with a relational database (**PostgreSQL / MySQL / SQLite**) dashboard with full **CRUD** operations and **open-source neural Text-to-Speech (`edge-tts`)**.

> **Zero Gemini API / Zero Paid Proprietary Keys**: Runs 100% on self-deployed open-source `faster-whisper` and `edge-tts` (with an optional free-tier Groq Whisper API fallback if `GROQ_API_KEY` is supplied).

## Features

- **Real-Time Multilingual Streaming STT (`/ws/transcribe`)**:
  - Browser captures microphone audio via `AudioWorklet` (`static/pcm-processor.js`), resamples to 16kHz mono Int16 PCM, and streams chunks over WebSocket.
  - Energy-based VAD + rolling partial transcription (`partial`) + automatic utterance finalization (`final`) on pause.
  - Supports **Hindi + English (Hinglish)**, **Auto-Detect Multilingual**, **Hindi**, **English**, **Marathi**, **Bengali**, **Tamil**, **Spanish**, **French**, and more.
- **Audio File Upload Transcription (`POST /api/transcribe/file`)**:
  - Upload `.wav`, `.mp3`, `.webm`, `.ogg`, or `.m4a` clips decoded in-memory via PyAV (`av`) without requiring external `ffmpeg`.
- **Relational Database & Full CRUD Dashboard (`/api/transcriptions`)**:
  - Two normalized tables with cascade foreign-key relationship (`transcriptions` -> `transcription_segments`).
  - **Create** (save live session, upload audio, or create manual note), **Read** (search, language filter, pinned filter, live stats), **Update** (edit title, text, language tags, notes, pin/unpin), **Delete**, and **Export** (`.txt`, `.json`, `.srt`).
  - Works with **PostgreSQL**, **MySQL**, or zero-config local **SQLite**.
- **Open-Source Multilingual Text-to-Speech (`POST /api/tts`)**:
  - Plays back live or saved transcripts using `edge-tts` neural voices (automatically choosing Hindi/English voices like `hi-IN-SwaraNeural` or `en-IN-NeerjaNeural`), with browser `SpeechSynthesis` fallback.

---

## Local Setup (Python 3.12)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser.

---

## Docker + PostgreSQL (End-to-End Stack)

Run the application together with **PostgreSQL 16** in one command:

```bash
docker compose up --build
```

This starts:
- `db`: PostgreSQL 16 (`speech_db`) with persistent volume
- `app`: FastAPI + `faster-whisper` on `http://localhost:8000`

---

## Testing

```bash
pytest -v
```

Includes automated tests for health/status, full CRUD + search/filter/stats/export, `edge-tts` -> `faster-whisper` roundtrip, and real-time WebSocket multilingual Hindi + English streaming.

---

## Free Deployment Guides

### Option 1: Hugging Face Spaces (16 GB Free RAM) + Neon PostgreSQL (Fastest)
1. Create a free PostgreSQL database on [Neon](https://neon.tech) and copy its `DATABASE_URL` (`postgresql://...`).
2. Create a new **Docker** Space on Hugging Face Spaces and push this repo (`app_port: 8000` is preconfigured above).
3. Add `DATABASE_URL` (and optionally `WHISPER_MODEL_SIZE=small` for even higher Hindi+English accuracy on HF's 16GB RAM) in **Space Settings -> Variables and secrets**.

### Option 2: Render (`render.yaml` Blueprint)
1. Push this repository to GitHub.
2. In Render Dashboard, click **New + -> Blueprint** and connect your GitHub repo.
3. Render automatically provisions the `voxscribe-db` PostgreSQL database and `voxscribe-multilingual-stt` Docker web service using `render.yaml`.
