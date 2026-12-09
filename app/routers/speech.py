"""Real-time WebSocket STT, file upload STT, and Text-to-Speech endpoints."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from app.config import get_settings
from app.schemas import TTSRequest
from app.stt_service import (
    StreamingTranscriptionSession,
    engine_manager,
    transcribe_file_sync,
    transcribe_with_groq_fallback,
)
from app.tts_service import AVAILABLE_VOICES, synthesize_speech_mp3

router = APIRouter(tags=["speech"])


@router.get("/api/speech/status")
def speech_status() -> dict[str, Any]:
    """Return current STT/TTS engine status and available TTS voices."""
    return {
        "stt": engine_manager.status(),
        "tts": {
            "engine": "edge-tts (free multilingual neural TTS)",
            "voices": AVAILABLE_VOICES,
        },
    }


@router.post("/api/transcribe/file")
async def transcribe_uploaded_file(
    file: UploadFile = File(...),
    language_mode: str = Form(default="multilingual"),
    use_cloud_fallback: bool = Form(default=False),
) -> dict[str, Any]:
    """Transcribe an uploaded audio file (.wav, .mp3, .webm, .ogg, .m4a)."""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    filename = file.filename or "audio.webm"
    settings = get_settings()

    if use_cloud_fallback and settings.groq_api_key.strip():
        result = await transcribe_with_groq_fallback(content, filename, language_mode)
    else:
        result = await asyncio.to_thread(transcribe_file_sync, content, filename, language_mode)

    return {
        "text": result.text,
        "language": result.language,
        "confidence": result.confidence,
        "segments": result.segments,
        "engine": result.engine,
    }


@router.post("/api/tts")
async def text_to_speech(payload: TTSRequest) -> Response:
    """Convert text (Hindi, English, or Hinglish) to MP3 speech."""
    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        audio_bytes, selected_voice = await synthesize_speech_mp3(
            text=cleaned,
            voice=payload.voice,
            rate=payload.rate,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TTS synthesis failed: {exc}") from exc

    if not audio_bytes:
        raise HTTPException(status_code=502, detail="TTS engine returned empty audio.")

    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={"X-TTS-Voice": selected_voice},
    )


@router.websocket("/ws/transcribe")
async def websocket_transcribe(
    websocket: WebSocket,
    language_mode: str = Query(default="multilingual"),
) -> None:
    """Stream 16kHz Int16 mono PCM audio over WebSocket for real-time multilingual STT."""
    await websocket.accept()
    session = StreamingTranscriptionSession(language_mode=language_mode)
    infer_lock = asyncio.Lock()
    send_lock = asyncio.Lock()

    async def safe_send(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(payload, ensure_ascii=False))

    # Ensure Whisper model is warmed up in background without blocking WS handshake
    async def warm_model() -> None:
        if not engine_manager.status()["model_loaded"]:
            await safe_send({"type": "status", "state": "loading", "message": "Loading local Whisper model..."})
        try:
            await asyncio.to_thread(engine_manager.get_model)
            await safe_send({"type": "ready", "state": "ready", "stt": engine_manager.status()})
        except Exception as exc:
            await safe_send({"type": "error", "message": f"Failed to load Whisper model: {exc}"})

    asyncio.create_task(warm_model())

    async def run_partial() -> None:
        if infer_lock.locked():
            return
        async with infer_lock:
            try:
                msg = await session.process_partial()
                if msg:
                    await safe_send(msg)
            except Exception as exc:
                await safe_send({"type": "error", "message": f"Partial transcription error: {exc}"})

    async def run_finalize() -> None:
        async with infer_lock:
            try:
                msg = await session.finalize_utterance()
                if msg:
                    await safe_send(msg)
            except Exception as exc:
                await safe_send({"type": "error", "message": f"Final transcription error: {exc}"})

    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break

            if "bytes" in packet and packet["bytes"] is not None:
                rms = session.append_pcm_int16(packet["bytes"])
                if not engine_manager.status()["model_loaded"]:
                    continue

                if session.should_finalize():
                    asyncio.create_task(run_finalize())
                elif session.should_emit_partial():
                    asyncio.create_task(run_partial())
                # Send lightweight audio level updates occasionally if needed
                _ = rms

            elif "text" in packet and packet["text"] is not None:
                try:
                    cmd = json.loads(packet["text"])
                except json.JSONDecodeError:
                    continue

                cmd_type = cmd.get("type")
                if cmd_type == "config":
                    new_mode = cmd.get("language_mode", "multilingual")
                    session.set_language_mode(new_mode)
                    await safe_send({"type": "config_ack", "language_mode": session.language_mode})
                elif cmd_type == "flush":
                    await run_finalize()
                    await safe_send({"type": "flushed"})
                elif cmd_type == "ping":
                    await safe_send({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
