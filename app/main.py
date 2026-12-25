"""HTTP API around the projection engine.

Run locally:  uvicorn app.main:app --reload
Docs:         http://localhost:8000/docs

Routes live in app/routes/, one file per area. Shared dependencies (database
session, caller, tenant lookup, job queue) are in app/deps.py.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from engine import ENGINE_VERSION

from .config import Settings
from .limits import make_counter
from .models import Base
from .routes import (
    actuals,
    auth,
    connections,
    conversations,
    devices,
    forecasts,
    jobs,
    keys,
    overview,
    questions,
    saved_ideas,
    tenant_config,
    tenants,
    usage,
)

log = logging.getLogger("forecast_api")

ROUTERS = [
    # existing API (snake_case)
    keys, tenants, actuals, forecasts, jobs,
    # mobile app API (camelCase; see docs/mobile-api-plan.md)
    auth, tenant_config, overview, questions, conversations, saved_ideas, connections, usage, devices,
]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    engine = create_engine(settings.database_url, pool_pre_ping=True, connect_args=connect_args)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fine for now; switch to Alembic migrations once the schema starts changing.
        Base.metadata.create_all(engine)
        if not settings.api_key:
            log.warning("API_KEY is not set: the API is open. Set it before deploying.")
        yield
        engine.dispose()

    app = FastAPI(title="Financial Projection Engine", version=ENGINE_VERSION, lifespan=lifespan)
    app.state.settings = settings
    app.state.SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    app.state.celery = None
    app.state.counter = make_counter(settings.broker_url)
    if settings.broker_url:
        from .worker import make_celery

        app.state.celery = make_celery(settings.broker_url)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.get("/health")
    def health():
        return {"status": "ok", "engine_version": ENGINE_VERSION}

    for module in ROUTERS:
        app.include_router(module.router)
    return app


app = create_app()
