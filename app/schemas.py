"""Pydantic schemas for request validation and API responses."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class SegmentBase(BaseModel):
    speaker: str = Field(default="Speaker", max_length=60)
    text: str = Field(..., min_length=1)
    language: str = Field(default="", max_length=20)
    start_time: float = Field(default=0.0, ge=0.0)
    end_time: float = Field(default=0.0, ge=0.0)
    confidence: float | None = None


class SegmentResponse(SegmentBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    transcription_id: int
    created_at: datetime


class TranscriptionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    text: str = Field(..., min_length=1)
    language_mode: str = Field(default="multilingual", max_length=50)
    detected_languages: str = Field(default="", max_length=120)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    engine: str = Field(default="faster-whisper", max_length=50)
    notes: str = Field(default="")
    is_pinned: bool = Field(default=False)
    segments: list[SegmentBase] = Field(default_factory=list)


class TranscriptionUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    text: str | None = Field(default=None, min_length=1)
    language_mode: str | None = Field(default=None, max_length=50)
    detected_languages: str | None = Field(default=None, max_length=120)
    notes: str | None = None
    is_pinned: bool | None = None


class TranscriptionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    text: str
    language_mode: str
    detected_languages: str
    duration_seconds: float
    word_count: int
    engine: str
    notes: str
    is_pinned: bool
    created_at: datetime
    updated_at: datetime
    segments: list[SegmentResponse] = Field(default_factory=list)


class TranscriptionListResponse(BaseModel):
    items: list[TranscriptionResponse]
    total: int
    limit: int
    offset: int


class DashboardStats(BaseModel):
    total_transcriptions: int
    total_words: int
    total_duration_seconds: float
    pinned_count: int
    languages: dict[str, int]


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    voice: str = Field(default="auto", max_length=80)
    rate: str = Field(default="+0%", max_length=16)
