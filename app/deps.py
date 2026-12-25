"""FastAPI dependencies shared by the route files.

create_app() puts the settings, the session factory and the job queue on
app.state; these read them from the request, so route files need no closures.
"""
from __future__ import annotations

import logging
import uuid
from typing import Iterator

from fastapi import BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from .auth import Principal, authenticate
from .config import Settings
from .jobs import NoData, execute_job
from .jobs import load_financials as _load_financials
from .models import Job, Tenant

log = logging.getLogger("forecast_api")


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.SessionLocal() as session:
        yield session


def require_api_key(request: Request, db: Session = Depends(get_db)) -> Principal:
    return authenticate(request, db, request.app.state.settings.api_key)


def get_tenant(
    tenant_id: uuid.UUID,
    who: Principal = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> Tenant:
    # A caller asking for a tenant it may not see gets the same answer as for a
    # tenant that doesn't exist, so it can't learn which tenants exist.
    tenant = db.get(Tenant, tenant_id) if who.may_access(tenant_id) else None
    if not tenant:
        raise HTTPException(status_code=404, detail="Tenant not found")
    return tenant


def require_admin(who: Principal = Depends(require_api_key)) -> Principal:
    if not who.can_manage_keys:
        raise HTTPException(status_code=403, detail="Only the admin key can manage API keys")
    return who


def require_server(who: Principal = Depends(require_api_key)) -> Principal:
    """Key callers only, not people signed in to the app: upload, raw jobs,
    /query and running forecasts on demand. Keeps what a stolen phone session
    can do small."""
    if not who.is_server:
        raise HTTPException(status_code=403, detail="This can't be done from the app.")
    return who


def require_service(who: Principal = Depends(require_api_key)) -> Principal:
    """Admin or service callers only (e.g. setting a company up)."""
    if who.kind not in ("admin", "service", "open"):
        raise HTTPException(status_code=403, detail="Only GaltonKS staff can do this.")
    return who


def load_financials(db: Session, tenant_id: uuid.UUID):
    try:
        return _load_financials(db, tenant_id)
    except NoData as e:
        raise HTTPException(status_code=422, detail=str(e))


def load_monthly(db: Session, tenant_id: uuid.UUID):
    return load_financials(db, tenant_id)[0]


def enqueue(
    request: Request,
    db: Session,
    tenant: Tenant,
    kind: str,
    body: dict,
    background: BackgroundTasks,
    job_id: uuid.UUID | None = None,
) -> Job:
    load_monthly(db, tenant.id)  # fail fast if there's no data
    job = Job(tenant_id=tenant.id, kind=kind, request=body)
    if job_id is not None:
        job.id = job_id
    db.add(job)
    db.commit()
    celery = request.app.state.celery
    if celery is None:
        background.add_task(execute_job, request.app.state.SessionLocal, job.id)
        return job
    try:
        from .worker import TASK_NAME

        celery.send_task(TASK_NAME, args=[str(job.id)])
    except Exception as e:
        log.exception("could not enqueue job %s", job.id)
        job.status, job.error = "failed", f"Could not reach the job queue ({e.__class__.__name__})"
        db.commit()
        raise HTTPException(status_code=503, detail="Job queue unavailable, try again shortly")
    return job
