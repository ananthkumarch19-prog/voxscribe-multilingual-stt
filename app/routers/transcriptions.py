"""CRUD, search, stats, and export endpoints for transcriptions."""

import json
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy import desc, func, or_
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import Transcription, TranscriptionSegment
from app.schemas import (
    DashboardStats,
    TranscriptionCreate,
    TranscriptionListResponse,
    TranscriptionResponse,
    TranscriptionUpdate,
)

router = APIRouter(prefix="/api/transcriptions", tags=["transcriptions"])


def _compute_word_count(text: str) -> int:
    return len([w for w in text.strip().split() if w])


def _auto_title(text: str) -> str:
    words = text.strip().split()
    if not words:
        return "Untitled Transcription"
    snippet = " ".join(words[:7])
    return f"{snippet}..." if len(words) > 7 else snippet


@router.get("/stats", response_model=DashboardStats)
def get_dashboard_stats(db: Session = Depends(get_db)) -> DashboardStats:
    """Return aggregate statistics for the transcription dashboard."""
    row = db.query(
        func.count(Transcription.id),
        func.coalesce(func.sum(Transcription.word_count), 0),
        func.coalesce(func.sum(Transcription.duration_seconds), 0.0),
    ).one()

    pinned_count = (
        db.query(func.count(Transcription.id))
        .filter(Transcription.is_pinned.is_(True))
        .scalar()
        or 0
    )

    lang_counts: dict[str, int] = {}
    for (langs,) in db.query(Transcription.detected_languages).all():
        if not langs:
            continue
        for code in [c.strip().lower() for c in langs.split(",") if c.strip()]:
            lang_counts[code] = lang_counts.get(code, 0) + 1

    return DashboardStats(
        total_transcriptions=int(row[0] or 0),
        total_words=int(row[1] or 0),
        total_duration_seconds=round(float(row[2] or 0.0), 2),
        pinned_count=int(pinned_count),
        languages=lang_counts,
    )


@router.get("", response_model=TranscriptionListResponse)
def list_transcriptions(
    search: str | None = Query(default=None, description="Search title, text, or notes"),
    language: str | None = Query(default=None, description="Filter by language mode or detected code"),
    pinned_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> TranscriptionListResponse:
    """List transcriptions with search, filtering, and pagination."""
    query = db.query(Transcription).options(selectinload(Transcription.segments))

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Transcription.title.ilike(pattern),
                Transcription.text.ilike(pattern),
                Transcription.notes.ilike(pattern),
            )
        )

    if language and language.strip() and language.strip().lower() != "all":
        lang = language.strip()
        query = query.filter(
            or_(
                Transcription.language_mode.ilike(f"%{lang}%"),
                Transcription.detected_languages.ilike(f"%{lang}%"),
            )
        )

    if pinned_only:
        query = query.filter(Transcription.is_pinned.is_(True))

    total = query.count()
    items = (
        query.order_by(desc(Transcription.is_pinned), desc(Transcription.created_at), desc(Transcription.id))
        .offset(offset)
        .limit(limit)
        .all()
    )
    return TranscriptionListResponse(items=items, total=total, limit=limit, offset=offset)


@router.post("", response_model=TranscriptionResponse, status_code=status.HTTP_201_CREATED)
def create_transcription(
    payload: TranscriptionCreate,
    db: Session = Depends(get_db),
) -> Transcription:
    """Create and persist a new transcription with optional timestamped segments."""
    cleaned_text = payload.text.strip()
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Transcription text cannot be empty.")

    title = (payload.title or "").strip() or _auto_title(cleaned_text)

    detected_langs = payload.detected_languages.strip()
    if not detected_langs and payload.segments:
        unique_langs = []
        for seg in payload.segments:
            code = seg.language.strip().lower()
            if code and code not in unique_langs:
                unique_langs.append(code)
        detected_langs = ", ".join(unique_langs)

    record = Transcription(
        title=title,
        text=cleaned_text,
        language_mode=payload.language_mode.strip() or "multilingual",
        detected_languages=detected_langs,
        duration_seconds=round(payload.duration_seconds, 2),
        word_count=_compute_word_count(cleaned_text),
        engine=payload.engine.strip() or "faster-whisper",
        notes=payload.notes.strip(),
        is_pinned=payload.is_pinned,
    )

    for seg in payload.segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue
        record.segments.append(
            TranscriptionSegment(
                speaker=seg.speaker.strip() or "Speaker",
                text=seg_text,
                language=seg.language.strip().lower(),
                start_time=seg.start_time,
                end_time=seg.end_time,
                confidence=seg.confidence,
            )
        )

    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get("/{transcription_id}", response_model=TranscriptionResponse)
def get_transcription(
    transcription_id: int,
    db: Session = Depends(get_db),
) -> Transcription:
    """Fetch a single transcription by ID."""
    record = (
        db.query(Transcription)
        .options(selectinload(Transcription.segments))
        .filter(Transcription.id == transcription_id)
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found.")
    return record


@router.patch("/{transcription_id}", response_model=TranscriptionResponse)
def update_transcription(
    transcription_id: int,
    payload: TranscriptionUpdate,
    db: Session = Depends(get_db),
) -> Transcription:
    """Update a transcription's title, text, language tags, notes, or pin state."""
    record = (
        db.query(Transcription)
        .options(selectinload(Transcription.segments))
        .filter(Transcription.id == transcription_id)
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found.")

    if payload.title is not None:
        cleaned_title = payload.title.strip()
        if not cleaned_title:
            raise HTTPException(status_code=400, detail="Title cannot be empty.")
        record.title = cleaned_title

    if payload.text is not None:
        cleaned_text = payload.text.strip()
        if not cleaned_text:
            raise HTTPException(status_code=400, detail="Transcription text cannot be empty.")
        record.text = cleaned_text
        record.word_count = _compute_word_count(cleaned_text)

    if payload.language_mode is not None:
        record.language_mode = payload.language_mode.strip() or record.language_mode

    if payload.detected_languages is not None:
        record.detected_languages = payload.detected_languages.strip()

    if payload.notes is not None:
        record.notes = payload.notes.strip()

    if payload.is_pinned is not None:
        record.is_pinned = payload.is_pinned

    db.commit()
    db.refresh(record)
    return record


@router.delete("/{transcription_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_transcription(
    transcription_id: int,
    db: Session = Depends(get_db),
) -> Response:
    """Delete a transcription and its segments."""
    record = db.query(Transcription).filter(Transcription.id == transcription_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found.")

    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _format_srt_time(seconds: float) -> str:
    ms = int(round((seconds % 1) * 1000))
    total_sec = int(seconds)
    s = total_sec % 60
    m = (total_sec // 60) % 60
    h = total_sec // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


@router.get("/{transcription_id}/export")
def export_transcription(
    transcription_id: int,
    fmt: str = Query(default="txt", pattern="^(txt|json|srt)$"),
    db: Session = Depends(get_db),
) -> Response:
    """Export a saved transcription in TXT, JSON, or SRT format."""
    record = (
        db.query(Transcription)
        .options(selectinload(Transcription.segments))
        .filter(Transcription.id == transcription_id)
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Transcription not found.")

    safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in record.title[:40]).strip("_") or f"transcript_{record.id}"

    if fmt == "json":
        payload = {
            "id": record.id,
            "title": record.title,
            "text": record.text,
            "language_mode": record.language_mode,
            "detected_languages": record.detected_languages,
            "duration_seconds": record.duration_seconds,
            "word_count": record.word_count,
            "engine": record.engine,
            "notes": record.notes,
            "created_at": record.created_at.isoformat() if record.created_at else None,
            "segments": [
                {
                    "speaker": s.speaker,
                    "text": s.text,
                    "language": s.language,
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                }
                for s in record.segments
            ],
        }
        return Response(
            content=json.dumps(payload, ensure_ascii=False, indent=2),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_slug}.json"'},
        )

    if fmt == "srt":
        lines = []
        if record.segments:
            for idx, seg in enumerate(record.segments, start=1):
                end_t = seg.end_time if seg.end_time > seg.start_time else seg.start_time + 2.0
                lines.append(f"{idx}\n{_format_srt_time(seg.start_time)} --> {_format_srt_time(end_t)}\n{seg.text}\n")
        else:
            dur = record.duration_seconds if record.duration_seconds > 0 else 5.0
            lines.append(f"1\n{_format_srt_time(0.0)} --> {_format_srt_time(dur)}\n{record.text}\n")
        return Response(
            content="\n".join(lines),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_slug}.srt"'},
        )

    txt_content = (
        f"Title: {record.title}\n"
        f"Languages: {record.detected_languages or record.language_mode}\n"
        f"Duration: {record.duration_seconds:.1f}s | Words: {record.word_count}\n"
        f"Engine: {record.engine}\n"
        f"Created: {record.created_at}\n"
        f"{'-' * 50}\n\n"
        f"{record.text}\n"
    )
    if record.notes:
        txt_content += f"\nNotes:\n{record.notes}\n"

    return Response(
        content=txt_content,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_slug}.txt"'},
    )
