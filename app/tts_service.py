"""Open-source multilingual Text-to-Speech service using edge-tts."""

from __future__ import annotations

import re
import edge_tts

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

AVAILABLE_VOICES = [
    {"id": "auto", "label": "Auto (Hindi / English)", "lang": "multilingual"},
    {"id": "hi-IN-SwaraNeural", "label": "Swara (Hindi + English, Female)", "lang": "hi-IN"},
    {"id": "hi-IN-MadhurNeural", "label": "Madhur (Hindi + English, Male)", "lang": "hi-IN"},
    {"id": "en-IN-NeerjaNeural", "label": "Neerja (Indian English, Female)", "lang": "en-IN"},
    {"id": "en-IN-PrabhatNeural", "label": "Prabhat (Indian English, Male)", "lang": "en-IN"},
    {"id": "en-US-AriaNeural", "label": "Aria (US English, Female)", "lang": "en-US"},
    {"id": "en-US-GuyNeural", "label": "Guy (US English, Male)", "lang": "en-US"},
]


def choose_voice(text: str, requested_voice: str = "auto") -> str:
    """Pick a neural voice based on script detection when set to auto."""
    voice = (requested_voice or "auto").strip()
    if voice and voice != "auto":
        return voice
    if DEVANAGARI_RE.search(text):
        return "hi-IN-SwaraNeural"
    return "en-IN-NeerjaNeural"


async def synthesize_speech_mp3(
    text: str,
    voice: str = "auto",
    rate: str = "+0%",
) -> tuple[bytes, str]:
    """Synthesize MP3 audio bytes for the given text using edge-tts."""
    selected_voice = choose_voice(text, voice)
    communicator = edge_tts.Communicate(text=text, voice=selected_voice, rate=rate)
    chunks: list[bytes] = []
    async for msg in communicator.stream():
        if msg["type"] == "audio":
            chunks.append(msg["data"])
    return b"".join(chunks), selected_voice
