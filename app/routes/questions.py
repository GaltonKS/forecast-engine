"""Ask Galton questions in the app's shape (mobile endpoints 7 and 8).

STUB (Task 0.1): POST returns a queued job and GET returns a finished sample
answer, without running the model. Task 1.4 wraps real query jobs.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from ..deps import get_tenant
from ..mobile_schema import QueryJob, QuestionIn
from ..models import Tenant
from . import _samples
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])


@router.post("/tenants/{tenant_id}/questions", response_model=QueryJob, status_code=202)
def ask(body: QuestionIn, tenant: Tenant = Depends(get_tenant)):
    return QueryJob(id=str(uuid.uuid4()), status="queued", question=body.question,
                    created_at=datetime.now(timezone.utc))


@router.get("/tenants/{tenant_id}/questions/{job_id}", response_model=QueryJob)
def read_question(job_id: uuid.UUID, tenant: Tenant = Depends(get_tenant)):
    return _samples.query_job(str(job_id))
