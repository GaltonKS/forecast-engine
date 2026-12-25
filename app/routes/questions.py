"""Ask Galton questions in the app's shape (mobile endpoints 7 and 8).

POST queues a query job. GET maps that job into {answer, range, rangeLabel,
assumptions}, with every number written by llm/answer.py from engine output.
"""
from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from llm.answer import app_result, plain_error, unsupported_error
from llm.schema import QueryRequest

from .. import jobs as jobs_mod
from ..auth import Principal
from ..config import Settings
from ..deps import enqueue, get_db, get_settings, get_tenant, require_api_key
from ..jobs import expire_stale_jobs
from ..mobile_schema import QueryJob, QuestionIn
from ..models import Job, JobNotify, Tenant
from ..push import notify_job

router = APIRouter()

DAY = timedelta(days=1)
LIMIT_REACHED = "You've reached today's question limit. Try again tomorrow."
NOT_CONFIGURED = "Questions aren't available right now."


def _job_out(job: Job) -> QueryJob:
    question = (job.request or {}).get("prompt") or ""
    out = QueryJob(id=str(job.id), status=job.status, question=question, created_at=job.created_at)
    if job.status in ("queued", "running"):
        return out
    if job.status == "failed":
        out.status = "failed"
        out.error = plain_error(job.error)
        return out
    payload = job.result or {}
    intent = (payload.get("interpretation") or {}).get("intent")
    if intent == "unsupported" or payload.get("comparison") is None:
        out.status = "failed"
        reason = (payload.get("interpretation") or {}).get("unsupported_reason")
        out.error = unsupported_error(reason)
        return out
    try:
        out.result = app_result(payload)
    except ValueError as e:
        out.status = "failed"
        out.error = str(e)
    return out


@router.post("/tenants/{tenant_id}/questions", response_model=QueryJob, status_code=202)
def ask(
    body: QuestionIn,
    background: BackgroundTasks,
    request: Request,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    who: Principal = Depends(require_api_key),
):
    if not jobs_mod.llm_config().configured:
        raise HTTPException(status_code=503, detail=NOT_CONFIGURED)
    counter = request.app.state.counter
    key = f"questions:{tenant.id}"
    if counter.get(key) >= settings.question_daily_limit:
        raise HTTPException(status_code=429, detail=LIMIT_REACHED)
    query = QueryRequest(prompt=body.question)
    job = enqueue(request, db, tenant, "query", query.model_dump(mode="json"), background)
    if who.kind == "user" and who.user_id is not None:
        db.add(JobNotify(job_id=job.id, tenant_id=tenant.id, user_id=who.user_id))
        db.commit()
        db.refresh(job)
        if job.status in ("done", "failed"):
            notify_job(db, job.id)
    counter.hit(key, DAY)
    return _job_out(job)


@router.get("/tenants/{tenant_id}/questions/{job_id}", response_model=QueryJob)
def read_question(
    job_id: uuid.UUID,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    expire_stale_jobs(db, tenant.id, timedelta(minutes=settings.job_timeout_minutes))
    job = db.get(Job, job_id)
    if job is None or job.tenant_id != tenant.id or job.kind != "query":
        raise HTTPException(status_code=404, detail="Question not found")
    return _job_out(job)
