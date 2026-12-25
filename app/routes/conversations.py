"""Conversation endpoints C1 to C3.

POST a turn queues a job, like questions do. GET polls that turn. Option A:
the posted message is echoed on the response and is not written onto the
conversation tables.
"""
from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from .. import jobs as jobs_mod
from ..auth import Principal
from ..config import Settings
from ..conversation_state import (
    create_turn,
    get_conversation,
    job_request,
    start_conversation,
    sync_turn,
    turn_out,
)
from ..deps import enqueue, get_db, get_settings, get_tenant, load_financials, require_api_key
from ..jobs import expire_stale_jobs
from ..mobile_schema import Conversation as ConversationOut
from ..mobile_schema import Turn, TurnIn
from ..models import ConversationTurn, Job, Tenant

router = APIRouter()

DAY = timedelta(days=1)
LIMIT_REACHED = "You've reached today's conversation limit. Try again tomorrow."
NOT_CONFIGURED = "Conversations aren't available right now."


def _history(body: TurnIn) -> list[dict]:
    return [{"role": item.role, "text": item.text} for item in (body.history or [])]


@router.post("/tenants/{tenant_id}/conversations", response_model=ConversationOut)
def start(
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    who: Principal = Depends(require_api_key),
):
    row = start_conversation(db, tenant, who.user_id)
    return ConversationOut(id=str(row.id), created_at=row.created_at)


@router.post(
    "/tenants/{tenant_id}/conversations/{conversation_id}/turns",
    response_model=Turn,
    status_code=202,
)
def post_turn(
    conversation_id: uuid.UUID,
    body: TurnIn,
    background: BackgroundTasks,
    request: Request,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    conv = get_conversation(db, tenant, conversation_id)
    if not jobs_mod.llm_config().configured:
        raise HTTPException(status_code=503, detail=NOT_CONFIGURED)
    counter = request.app.state.counter
    key = f"turns:{tenant.id}"
    if counter.get(key) >= settings.turn_daily_limit:
        raise HTTPException(status_code=429, detail=LIMIT_REACHED)
    load_financials(db, tenant.id)
    turn = create_turn(db, conv)
    payload = job_request(conv, turn, body.message, _history(body))
    enqueue(request, db, tenant, "turn", payload, background, job_id=turn.id)
    counter.hit(key, DAY)
    return turn_out(turn, body.message)


@router.get(
    "/tenants/{tenant_id}/conversations/{conversation_id}/turns/{turn_id}",
    response_model=Turn,
)
def read_turn(
    conversation_id: uuid.UUID,
    turn_id: uuid.UUID,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    expire_stale_jobs(db, tenant.id, timedelta(minutes=settings.job_timeout_minutes))
    conv = get_conversation(db, tenant, conversation_id)
    turn = db.get(ConversationTurn, turn_id)
    if turn is None or turn.conversation_id != conv.id:
        raise HTTPException(status_code=404, detail="Turn not found")
    job = db.get(Job, turn_id)
    if job is not None and (job.tenant_id != tenant.id or job.kind != "turn"):
        job = None
    sync_turn(db, turn, job)
    db.refresh(turn)
    message = ""
    if job is not None:
        message = (job.request or {}).get("message") or ""
    return turn_out(turn, message)
