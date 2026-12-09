"""Automated tests for CRUD API, exports, stats, TTS, and self-deployed Whisper STT."""

import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app


@pytest.fixture()
def client():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def _fk_on(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    test_engine.dispose()


def test_health_and_speech_status(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "stt_engine" in body

    sres = client.get("/api/speech/status")
    assert sres.status_code == 200
    sbody = sres.json()
    assert len(sbody["tts"]["voices"]) >= 3


def test_transcription_crud_search_stats_export(client: TestClient):
    # Create multilingual Hindi + English transcription with segments
    create_payload = {
        "title": "Team Sync Hinglish",
        "text": "नमस्ते everyone, आज हम real-time transcription project demo करेंगे।",
        "language_mode": "hi-en",
        "detected_languages": "hi, en",
        "duration_seconds": 12.5,
        "engine": "faster-whisper-base",
        "notes": "Demo recording",
        "is_pinned": False,
        "segments": [
            {
                "speaker": "Speaker",
                "text": "नमस्ते everyone,",
                "language": "hi",
                "start_time": 0.0,
                "end_time": 3.2,
                "confidence": 0.91,
            },
            {
                "speaker": "Speaker",
                "text": "आज हम real-time transcription project demo करेंगे।",
                "language": "hi",
                "start_time": 3.5,
                "end_time": 12.5,
                "confidence": 0.88,
            },
        ],
    }
    create_res = client.post("/api/transcriptions", json=create_payload)
    assert create_res.status_code == 201
    created = create_res.json()
    tid = created["id"]
    assert created["word_count"] == 9
    assert len(created["segments"]) == 2

    # Create a second English-only entry without explicit title (tests auto-title)
    second_res = client.post(
        "/api/transcriptions",
        json={
            "text": "Testing PostgreSQL and SQLite compatibility for speech dashboard.",
            "language_mode": "en",
            "detected_languages": "en",
            "duration_seconds": 5.0,
        },
    )
    assert second_res.status_code == 201
    assert second_res.json()["title"].startswith("Testing PostgreSQL")

    # Read / List / Search / Filter
    list_res = client.get("/api/transcriptions")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 2

    search_res = client.get("/api/transcriptions", params={"search": "नमस्ते"})
    assert search_res.status_code == 200
    assert search_res.json()["total"] == 1
    assert search_res.json()["items"][0]["id"] == tid

    lang_res = client.get("/api/transcriptions", params={"language": "en"})
    assert lang_res.status_code == 200
    assert lang_res.json()["total"] == 2

    # Update (PATCH)
    patch_res = client.patch(
        f"/api/transcriptions/{tid}",
        json={
            "title": "Updated Hinglish Sync",
            "text": "नमस्ते team, project deployment is ready.",
            "is_pinned": True,
        },
    )
    assert patch_res.status_code == 200
    updated = patch_res.json()
    assert updated["title"] == "Updated Hinglish Sync"
    assert updated["word_count"] == 6
    assert updated["is_pinned"] is True

    pinned_res = client.get("/api/transcriptions", params={"pinned_only": "true"})
    assert pinned_res.status_code == 200
    assert pinned_res.json()["total"] == 1

    # Stats
    stats_res = client.get("/api/transcriptions/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert stats["total_transcriptions"] == 2
    assert stats["pinned_count"] == 1
    assert stats["languages"]["en"] == 2

    # Export TXT, JSON, SRT
    for fmt in ("txt", "json", "srt"):
        exp_res = client.get(f"/api/transcriptions/{tid}/export", params={"fmt": fmt})
        assert exp_res.status_code == 200
        assert len(exp_res.content) > 10

    # Delete
    del_res = client.delete(f"/api/transcriptions/{tid}")
    assert del_res.status_code == 204

    missing_res = client.get(f"/api/transcriptions/{tid}")
    assert missing_res.status_code == 404


def test_tts_and_stt_roundtrip(client: TestClient):
    """Generate real spoken audio via open-source edge-tts and transcribe via faster-whisper."""
    tts_res = client.post(
        "/api/tts",
        json={"text": "Hello, welcome to our real time speech transcription test.", "voice": "en-IN-NeerjaNeural"},
    )
    assert tts_res.status_code == 200
    mp3_bytes = tts_res.content
    assert len(mp3_bytes) > 1000

    stt_res = client.post(
        "/api/transcribe/file",
        files={"file": ("sample.mp3", mp3_bytes, "audio/mpeg")},
        data={"language_mode": "en"},
    )
    assert stt_res.status_code == 200
    stt_data = stt_res.json()
    assert "speech" in stt_data["text"].lower() or "hello" in stt_data["text"].lower()
    assert stt_data["engine"].startswith("faster-whisper")


def test_websocket_streaming_handshake_and_pcm(client: TestClient):
    """Verify WebSocket /ws/transcribe accepts config, PCM frames, and flush."""
    with client.websocket_connect("/ws/transcribe?language_mode=hi-en") as ws:
        ws.send_text(json.dumps({"type": "ping"}))
        # Drain until pong (model loading/ready messages may arrive too)
        got_pong = False
        for _ in range(5):
            msg = json.loads(ws.receive_text())
            if msg.get("type") == "pong":
                got_pong = True
                break
        assert got_pong

        # Send 0.5s of quiet PCM and flush
        silent_pcm = np.zeros(8000, dtype=np.int16).tobytes()
        ws.send_bytes(silent_pcm)
        ws.send_text(json.dumps({"type": "flush"}))
        flushed = False
        for _ in range(5):
            msg = json.loads(ws.receive_text())
            if msg.get("type") == "flushed":
                flushed = True
                break
        assert flushed


def test_websocket_multilingual_hindi_english_stream(client: TestClient):
    """Stream spoken Hindi + English audio over WebSocket and verify real-time transcription."""
    from app.stt_service import _decode_audio_to_16k_float32

    tts_res = client.post(
        "/api/tts",
        json={
            "text": "नमस्ते, today we are testing real time speech to text.",
            "voice": "hi-IN-SwaraNeural",
        },
    )
    assert tts_res.status_code == 200
    pcm_float = _decode_audio_to_16k_float32(tts_res.content)
    pcm_int16 = (np.clip(pcm_float, -1.0, 1.0) * 32767.0).astype(np.int16)

    with client.websocket_connect("/ws/transcribe?language_mode=hi-en") as ws:
        # Wait until model signals ready
        for _ in range(10):
            msg = json.loads(ws.receive_text())
            if msg.get("type") == "ready":
                break

        # Stream in 4096-sample chunks
        for start in range(0, pcm_int16.size, 4096):
            chunk = pcm_int16[start : start + 4096].tobytes()
            ws.send_bytes(chunk)

        ws.send_text(json.dumps({"type": "flush"}))
        finals = []
        for _ in range(15):
            msg = json.loads(ws.receive_text())
            if msg.get("type") == "final":
                finals.append(msg["text"])
            elif msg.get("type") == "flushed":
                break

        combined = " ".join(finals).strip()
        assert len(combined) > 5

