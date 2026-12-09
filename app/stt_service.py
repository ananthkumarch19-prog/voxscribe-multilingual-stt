"""Self-deployed open-source Speech-to-Text service using faster-whisper."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np

from app.config import get_settings

SAMPLE_RATE = 16000

LANGUAGE_PROMPTS: dict[str, tuple[str | None, str | None]] = {
    "multilingual": (
        None,
        "Hello, नमस्ते, today we are speaking in Hindi और English together.",
    ),
    "hi-en": (
        None,
        "नमस्ते, आज हम Hindi और English mix करके बात कर रहे हैं। Yes, this is a bilingual Hinglish sentence.",
    ),
    "hi": ("hi", "नमस्ते, यह हिंदी भाषा में स्पष्ट बातचीत है।"),
    "en": ("en", None),
}

HALLUCINATION_PHRASES = {
    "thank you.",
    "thank you",
    "thanks for watching!",
    "thanks for watching.",
    "thank you for watching.",
    "you",
    "bye.",
    "bye",
    "subtitles by the amara.org community",
}


@dataclass
class STTResult:
    text: str
    language: str
    confidence: float | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)
    engine: str = "faster-whisper"


class WhisperEngineManager:
    """Thread-safe lazy loader for the self-hosted faster-whisper model."""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self._loading = False
        self._load_error: str | None = None
        self._loaded_model_size: str | None = None

    def get_model(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            self._loading = True
            self._load_error = None
            try:
                from faster_whisper import WhisperModel

                settings = get_settings()
                self._model = WhisperModel(
                    settings.whisper_model_size,
                    device=settings.whisper_device,
                    compute_type=settings.whisper_compute_type,
                    cpu_threads=settings.whisper_cpu_threads,
                    num_workers=1,
                )
                self._loaded_model_size = settings.whisper_model_size
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                raise
            finally:
                self._loading = False

    def status(self) -> dict[str, Any]:
        settings = get_settings()
        return {
            "primary_engine": "faster-whisper (open-source self-deployed)",
            "model_size": self._loaded_model_size or settings.whisper_model_size,
            "device": settings.whisper_device,
            "compute_type": settings.whisper_compute_type,
            "model_loaded": self._model is not None,
            "model_loading": self._loading,
            "load_error": self._load_error,
            "groq_fallback_configured": bool(settings.groq_api_key.strip()),
        }


engine_manager = WhisperEngineManager()


def _resolve_language_and_prompt(language_mode: str) -> tuple[str | None, str | None]:
    mode = (language_mode or "multilingual").strip().lower()
    if mode in LANGUAGE_PROMPTS:
        return LANGUAGE_PROMPTS[mode]
    if mode in {"auto", "all"}:
        return LANGUAGE_PROMPTS["multilingual"]
    return mode, None


def _is_hallucination(text: str, no_speech_prob: float, avg_logprob: float) -> bool:
    cleaned = text.strip().lower()
    if not cleaned:
        return True
    if cleaned in HALLUCINATION_PHRASES and no_speech_prob > 0.35:
        return True
    if no_speech_prob > 0.8 and avg_logprob < -1.1:
        return True
    return False


def transcribe_pcm_sync(
    pcm_float32: np.ndarray,
    language_mode: str = "multilingual",
    beam_size: int = 2,
    use_vad: bool = True,
) -> STTResult:
    """Transcribe a 16kHz float32 numpy audio array synchronously."""
    if pcm_float32.size < SAMPLE_RATE * 0.25:
        return STTResult(text="", language="", segments=[])

    model = engine_manager.get_model()
    language, initial_prompt = _resolve_language_and_prompt(language_mode)

    segments_gen, info = model.transcribe(
        pcm_float32,
        language=language,
        task="transcribe",
        beam_size=beam_size,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        vad_filter=use_vad,
        vad_parameters={"min_silence_duration_ms": 400, "speech_pad_ms": 200} if use_vad else None,
    )

    collected_texts: list[str] = []
    seg_list: list[dict[str, Any]] = []
    logprobs: list[float] = []

    for seg in segments_gen:
        seg_text = seg.text.strip()
        if _is_hallucination(seg_text, getattr(seg, "no_speech_prob", 0.0), getattr(seg, "avg_logprob", 0.0)):
            continue
        collected_texts.append(seg_text)
        prob = float(np.exp(seg.avg_logprob)) if hasattr(seg, "avg_logprob") else None
        if prob is not None:
            logprobs.append(prob)
        seg_list.append(
            {
                "text": seg_text,
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "language": getattr(info, "language", "") or "",
                "confidence": round(prob, 3) if prob is not None else None,
            }
        )

    full_text = " ".join(collected_texts).strip()
    detected_lang = getattr(info, "language", "") or ""
    avg_conf = round(sum(logprobs) / len(logprobs), 3) if logprobs else None

    return STTResult(
        text=full_text,
        language=detected_lang,
        confidence=avg_conf,
        segments=seg_list,
        engine=f"faster-whisper-{get_settings().whisper_model_size}",
    )


def _decode_audio_to_16k_float32(file_bytes: bytes) -> np.ndarray:
    """Decode any audio container (.wav, .mp3, .webm, .ogg, .m4a) to 16kHz mono float32."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(file_bytes), mode="r") as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in uploaded file.")

        for frame in container.decode(audio_stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames] if resampled_frames is not None else []
            for rf in resampled_frames:
                arr = rf.to_ndarray().reshape(-1)
                chunks.append(arr)

        # Flush resampler
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rf in flushed:
                chunks.append(rf.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    pcm_int16 = np.concatenate(chunks)
    return pcm_int16.astype(np.float32) / 32768.0


def transcribe_file_sync(
    file_bytes: bytes,
    filename: str = "audio.webm",
    language_mode: str = "multilingual",
) -> STTResult:
    """Transcribe an uploaded audio file using faster-whisper (PyAV decoded)."""
    _ = filename
    pcm_float32 = _decode_audio_to_16k_float32(file_bytes)
    if pcm_float32.size < SAMPLE_RATE * 0.1:
        return STTResult(text="", language="", segments=[])

    model = engine_manager.get_model()
    language, initial_prompt = _resolve_language_and_prompt(language_mode)

    segments_gen, info = model.transcribe(
        pcm_float32,
        language=language,
        task="transcribe",
        beam_size=get_settings().whisper_beam_size,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        vad_filter=False,
    )

    texts: list[str] = []
    seg_list: list[dict[str, Any]] = []
    probs: list[float] = []

    for seg in segments_gen:
        seg_text = seg.text.strip()
        if _is_hallucination(seg_text, getattr(seg, "no_speech_prob", 0.0), getattr(seg, "avg_logprob", 0.0)):
            continue
        texts.append(seg_text)
        prob = float(np.exp(seg.avg_logprob)) if hasattr(seg, "avg_logprob") else None
        if prob is not None:
            probs.append(prob)
        seg_list.append(
            {
                "text": seg_text,
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "language": getattr(info, "language", "") or "",
                "confidence": round(prob, 3) if prob is not None else None,
            }
        )

    return STTResult(
        text=" ".join(texts).strip(),
        language=getattr(info, "language", "") or "",
        confidence=round(sum(probs) / len(probs), 3) if probs else None,
        segments=seg_list,
        engine=f"faster-whisper-{get_settings().whisper_model_size}",
    )


async def transcribe_with_groq_fallback(
    file_bytes: bytes,
    filename: str = "audio.wav",
    language_mode: str = "multilingual",
) -> STTResult:
    """Optional free-tier Groq Whisper API transcription when GROQ_API_KEY is provided."""
    api_key = get_settings().groq_api_key.strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    language, initial_prompt = _resolve_language_and_prompt(language_mode)
    data: dict[str, Any] = {
        "model": "whisper-large-v3-turbo",
        "response_format": "verbose_json",
    }
    if language:
        data["language"] = language
    if initial_prompt:
        data["prompt"] = initial_prompt

    files = {"file": (filename, io.BytesIO(file_bytes), "application/octet-stream")}
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data=data,
            files=files,
        )
        resp.raise_for_status()
        body = resp.json()

    lang = body.get("language", "") or ""
    segs = [
        {
            "text": s.get("text", "").strip(),
            "start": round(float(s.get("start", 0.0)), 2),
            "end": round(float(s.get("end", 0.0)), 2),
            "language": lang,
            "confidence": None,
        }
        for s in body.get("segments", [])
        if s.get("text", "").strip()
    ]
    return STTResult(
        text=(body.get("text") or "").strip(),
        language=lang,
        segments=segs,
        engine="groq-whisper-large-v3-turbo",
    )


class StreamingTranscriptionSession:
    """Manages audio buffering, energy VAD, partial updates, and segment finalization."""

    SPEECH_RMS_THRESHOLD = 0.004
    PARTIAL_INTERVAL_SEC = 1.15
    SILENCE_FINALIZE_SEC = 1.15
    MAX_UTTERANCE_SEC = 14.0
    MIN_TRANSCRIBE_SEC = 0.45

    def __init__(self, language_mode: str = "multilingual") -> None:
        self.language_mode = language_mode
        self.buffer = np.zeros(0, dtype=np.float32)
        self.total_audio_sec = 0.0
        self.utterance_start_sec = 0.0
        self.has_speech = False
        self.last_speech_wall = 0.0
        self.last_partial_wall = 0.0
        self.last_partial_text = ""

    def set_language_mode(self, language_mode: str) -> None:
        self.language_mode = language_mode or "multilingual"

    def append_pcm_int16(self, pcm_bytes: bytes) -> float:
        """Append raw 16kHz Int16 mono PCM bytes and return chunk RMS."""
        if not pcm_bytes:
            return 0.0
        # Ensure even byte length for int16
        usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable_len <= 0:
            return 0.0

        samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
        chunk_sec = samples.size / SAMPLE_RATE
        now = time.monotonic()

        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        if rms >= self.SPEECH_RMS_THRESHOLD:
            if not self.has_speech:
                self.utterance_start_sec = self.total_audio_sec
                self.has_speech = True
            self.last_speech_wall = now

        # Keep up to 1.5s pre-speech context if speech hasn't started yet
        if not self.has_speech:
            max_pre = int(SAMPLE_RATE * 0.6)
            combined = np.concatenate([self.buffer, samples])
            self.buffer = combined[-max_pre:] if combined.size > max_pre else combined
        else:
            self.buffer = np.concatenate([self.buffer, samples])

        self.total_audio_sec += chunk_sec
        return rms

    def buffered_seconds(self) -> float:
        return self.buffer.size / SAMPLE_RATE

    def should_finalize(self) -> bool:
        if not self.has_speech or self.buffered_seconds() < self.MIN_TRANSCRIBE_SEC:
            return False
        now = time.monotonic()
        silence_elapsed = now - self.last_speech_wall
        if silence_elapsed >= self.SILENCE_FINALIZE_SEC:
            return True
        if self.buffered_seconds() >= self.MAX_UTTERANCE_SEC:
            return True
        return False

    def should_emit_partial(self) -> bool:
        if not self.has_speech or self.buffered_seconds() < self.MIN_TRANSCRIBE_SEC:
            return False
        now = time.monotonic()
        return (now - self.last_partial_wall) >= self.PARTIAL_INTERVAL_SEC

    async def process_partial(self) -> dict[str, Any] | None:
        self.last_partial_wall = time.monotonic()
        snapshot = self.buffer.copy()
        result = await asyncio.to_thread(
            transcribe_pcm_sync, snapshot, self.language_mode, 1, False
        )
        if not result.text or result.text == self.last_partial_text:
            return None
        self.last_partial_text = result.text
        return {
            "type": "partial",
            "text": result.text,
            "language": result.language,
            "start_time": round(self.utterance_start_sec, 2),
            "end_time": round(self.total_audio_sec, 2),
        }

    async def finalize_utterance(self) -> dict[str, Any] | None:
        if not self.has_speech or self.buffered_seconds() < self.MIN_TRANSCRIBE_SEC:
            self.reset_utterance()
            return None

        snapshot = self.buffer.copy()
        start_t = round(self.utterance_start_sec, 2)
        end_t = round(self.total_audio_sec, 2)
        self.reset_utterance()

        result = await asyncio.to_thread(
            transcribe_pcm_sync, snapshot, self.language_mode, get_settings().whisper_beam_size, False
        )
        if not result.text:
            return None

        return {
            "type": "final",
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "start_time": start_t,
            "end_time": end_t,
            "engine": result.engine,
        }

    def reset_utterance(self) -> None:
        self.buffer = np.zeros(0, dtype=np.float32)
        self.has_speech = False
        self.last_partial_text = ""
        self.last_partial_wall = 0.0
