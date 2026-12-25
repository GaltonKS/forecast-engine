"""Saved ideas (mobile endpoints 9 to 11).

POST copies the question and the app-shaped result from a finished query
job. The client never sends the numbers.
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from llm.answer import app_result

from ..auth import Principal
from ..deps import get_db, get_tenant, require_api_key
from ..mobile_schema import QueryResult, SavedIdea, SaveIdeaIn
from ..models import Job, SavedIdea as SavedIdeaRow, Tenant

router = APIRouter()

NOT_DONE = "That question isn't finished yet."
NOT_SAVED = "That question can't be saved."


def _out(row: SavedIdeaRow) -> SavedIdea:
    return SavedIdea(
        id=str(row.id),
        title=row.title,
        question=row.question,
        created_at=row.created_at,
        result=QueryResult.model_validate(row.result),
    )


def _require_user(who: Principal) -> Principal:
    if who.kind != "user":
        raise HTTPException(status_code=403, detail="Sign in to save an idea.")
    return who


@router.get("/tenants/{tenant_id}/saved-ideas", response_model=list[SavedIdea])
def list_saved_ideas(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
    """Newest first."""
    rows = db.scalars(
        select(SavedIdeaRow)
        .where(SavedIdeaRow.tenant_id == tenant.id)
        .order_by(SavedIdeaRow.created_at.desc())
    )
    return [_out(row) for row in rows]


@router.get("/tenants/{tenant_id}/saved-ideas/{idea_id}", response_model=SavedIdea)
def read_saved_idea(idea_id: uuid.UUID, tenant: Tenant = Depends(get_tenant),
                    db: Session = Depends(get_db)):
    row = db.get(SavedIdeaRow, idea_id)
    if row is None or row.tenant_id != tenant.id:
        raise HTTPException(status_code=404, detail="Saved idea not found")
    return _out(row)


@router.post("/tenants/{tenant_id}/saved-ideas", response_model=SavedIdea, status_code=201)
def save_idea(
    body: SaveIdeaIn,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    who: Principal = Depends(require_api_key),
):
    _require_user(who)
    try:
        job_id = uuid.UUID(body.job_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Question not found")
    job = db.get(Job, job_id)
    if job is None or job.tenant_id != tenant.id or job.kind != "query":
        raise HTTPException(status_code=404, detail="Question not found")
    if job.status != "done":
        raise HTTPException(status_code=409, detail=NOT_DONE)
    payload = job.result or {}
    intent = (payload.get("interpretation") or {}).get("intent")
    if intent == "unsupported" or payload.get("comparison") is None:
        raise HTTPException(status_code=409, detail=NOT_SAVED)
    try:
        result = app_result(payload)
    except ValueError:
        raise HTTPException(status_code=409, detail=NOT_SAVED)
    question = (job.request or {}).get("prompt") or ""
    title = (body.title or question).strip() or question
    row = SavedIdeaRow(
        tenant_id=tenant.id,
        user_id=who.user_id,
        job_id=job.id,
        title=title[:200],
        question=question,
        result=result.model_dump(mode="json", by_alias=True),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _out(row)
