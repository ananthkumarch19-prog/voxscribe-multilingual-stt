"""Main FastAPI entrypoint for VoxScribe Multilingual Speech-to-Text Studio."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.database import init_db
from app.routers import speech, transcriptions
from app.stt_service import engine_manager

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize relational database tables on startup."""
    init_db()
    yield


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Real-time multilingual Speech-to-Text (Hindi + English) with relational DB CRUD dashboard and open-source TTS.",
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(transcriptions.router)
app.include_router(speech.router)


@app.get("/api/health")
def health_check() -> dict:
    """Health check endpoint for local monitoring and deployment platforms."""
    db_scheme = settings.normalized_database_url.split("://", 1)[0]
    return {
        "status": "ok",
        "app": settings.app_name,
        "database_backend": db_scheme,
        "stt_engine": engine_manager.status(),
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index():
    """Serve the single-page studio and transcription dashboard UI."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return {"message": "VoxScribe API is running. Static UI not found."}
    return FileResponse(str(index_file))
