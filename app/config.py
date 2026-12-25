"""Settings, read from environment variables (set them in Render's dashboard)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _normalize_db_url(url: str) -> str:
    # Render gives postgres:// or postgresql://; SQLAlchemy needs the driver named.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


@dataclass
class Settings:
    database_url: str = field(
        default_factory=lambda: _normalize_db_url(os.getenv("DATABASE_URL", "sqlite:///./local.db"))
    )
    api_key: str | None = field(default_factory=lambda: os.getenv("API_KEY") or None)
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()
        ]
    )
    # Valkey/Redis URL for the Celery job queue. Unset: jobs run in the API
    # process after the response is sent (fine for local dev and tests).
    broker_url: str | None = field(
        default_factory=lambda: os.getenv("REDIS_URL") or os.getenv("BROKER_URL") or None
    )
    # A job still queued or running after this long is marked failed when read.
    job_timeout_minutes: float = field(
        default_factory=lambda: float(os.getenv("JOB_TIMEOUT_MINUTES", "10"))
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    )
    # App questions per tenant per day. Each one calls the GPU model.
    question_daily_limit: int = field(
        default_factory=lambda: int(os.getenv("QUESTION_DAILY_LIMIT", "50"))
    )
    # Conversation turns per tenant per day.
    turn_daily_limit: int = field(
        default_factory=lambda: int(os.getenv("TURN_DAILY_LIMIT", "150"))
    )
    # Usage events per signed-in user per hour.
    usage_hourly_limit: int = field(
        default_factory=lambda: int(os.getenv("USAGE_HOURLY_LIMIT", "600"))
    )
