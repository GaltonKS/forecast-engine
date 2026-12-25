"""Background jobs: forecasts, scenario comparisons and plain-language queries."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from engine import ForecastRequest
from engine.schema import ScenarioRequest
from llm.schema import QueryRequest

from .. import jobs as jobs_mod
from ..auth import Principal
from ..config import Settings
from ..deps import require_server, enqueue, get_db, get_settings, get_tenant
from ..jobs import expire_stale_jobs
from ..models import Job, Tenant

# Raw jobs and /query are for server callers; the app uses /questions.
# get_tenant runs first so another company's tenant looks like it doesn't exist.
router = APIRouter()


class JobSummary(BaseModel):
    id: uuid.UUID
    kind: Literal["forecast", "scenarios", "query", "turn"]
    status: Literal["queued", "running", "done", "failed"]
    error: str | None = None
    forecast_id: uuid.UUID | None = None  # forecast jobs: the saved forecast
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobOut(JobSummary):
    request: dict
    result: dict | None = None  # ForecastResponse, ScenarioComparison or QueryResult once done


def _job_summary(j: Job) -> dict:
    return dict(
        id=j.id, kind=j.kind, status=j.status, error=j.error, forecast_id=j.forecast_id,
        created_at=j.created_at, started_at=j.started_at, finished_at=j.finished_at,
    )


def _timeout(settings: Settings) -> timedelta:
    return timedelta(minutes=settings.job_timeout_minutes)


@router.post("/tenants/{tenant_id}/forecast-jobs", response_model=JobOut, status_code=202)
def start_forecast_job(
    body: ForecastRequest,
    background: BackgroundTasks,
    request: Request,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    _: Principal = Depends(require_server),
):
    """Queue a forecast (same body as POST /forecasts). Poll
    GET /tenants/{id}/jobs/{job_id} until status is done or failed."""
    job = enqueue(request, db, tenant, "forecast", body.model_dump(mode="json"), background)
    return JobOut(**_job_summary(job), request=job.request)


@router.post("/tenants/{tenant_id}/scenario-jobs", response_model=JobOut, status_code=202)
def start_scenario_job(
    body: ScenarioRequest,
    background: BackgroundTasks,
    request: Request,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    _: Principal = Depends(require_server),
):
    """Queue a baseline + scenarios comparison, e.g.
    {"scenarios": [{"name": "Hire 2", "adjustments": [{"line": "opex", "kind": "add",
    "value": 30000, "start": "2026-03-01"}]}]}"""
    job = enqueue(request, db, tenant, "scenarios", body.model_dump(mode="json"), background)
    return JobOut(**_job_summary(job), request=job.request)


@router.post("/tenants/{tenant_id}/query", response_model=JobOut, status_code=202)
def start_query(
    body: QueryRequest,
    background: BackgroundTasks,
    request: Request,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    _: Principal = Depends(require_server),
):
    """Ask in plain language, e.g. {"prompt": "What if we hire two engineers in
    March and raise prices 5% from April?"}. A model turns the prompt into
    scenarios, the engine runs them, and the job result has the
    interpretation (check how the prompt was read), any warnings, a summary,
    and the full comparison. {"run": false} only interprets."""
    if not jobs_mod.llm_config().configured:
        raise HTTPException(
            status_code=503,
            detail="LLM not configured on this server: set LLM_BASE_URL and LLM_MODEL",
        )
    job = enqueue(request, db, tenant, "query", body.model_dump(mode="json"), background)
    return JobOut(**_job_summary(job), request=job.request)


@router.get("/tenants/{tenant_id}/jobs/{job_id}", response_model=JobOut)
def read_job(
    job_id: uuid.UUID,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _: Principal = Depends(require_server),
):
    expire_stale_jobs(db, tenant.id, _timeout(settings))
    j = db.get(Job, job_id)
    if not j or j.tenant_id != tenant.id:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobOut(**_job_summary(j), request=j.request, result=j.result)


@router.get("/tenants/{tenant_id}/jobs", response_model=list[JobSummary])
def list_jobs(
    kind: Literal["forecast", "scenarios", "query", "turn"] | None = None,
    status: Literal["queued", "running", "done", "failed"] | None = None,
    limit: int = 50,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _: Principal = Depends(require_server),
):
    expire_stale_jobs(db, tenant.id, _timeout(settings))
    q = select(Job).where(Job.tenant_id == tenant.id)
    if kind:
        q = q.where(Job.kind == kind)
    if status:
        q = q.where(Job.status == status)
    rows = db.scalars(q.order_by(Job.created_at.desc()).limit(min(max(limit, 1), 200)))
    return [JobSummary(**_job_summary(j)) for j in rows]
