"""Conversation stubs (endpoints C1 to C3).

Sample Turn data in the app's shape, marked X-Stub: true, so the Ask screen
can be built against staging. Option A: the posted message is echoed on this
response and is not written to the database.
"""
from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from ..auth import Principal
from ..deps import get_db, get_tenant, require_api_key
from ..mobile_schema import (
    Conversation as ConversationOut,
    Metric,
    Range,
    RangeCard,
    Reply,
    Turn,
    TurnIn,
)
from ..models import Conversation, ConversationTurn, Tenant, utcnow
from ._samples import mark_stub

router = APIRouter()

KEEP = timedelta(days=30)
STUB_MESSAGE_FALLBACK = "Sample question"
SAMPLE_REPLY = Reply(
    text="Cash most likely ends March at $128K (likely range $71K to $176K).",
    cards=[
        RangeCard(
            kind="range",
            result_id="r1",
            range=Range(p10=71_000, p50=128_000, p90=176_000, unit="usd"),
            range_label="Cash at the end of March 2027",
        )
    ],
    suggestions=["What about April instead?", "How does that compare with today?"],
)
# POST echoes the owner's message; GET cannot, because Option A does not store it.
_STUB_MESSAGES: dict[uuid.UUID, str] = {}


def _conversation(db: Session, tenant: Tenant, conversation_id: uuid.UUID) -> Conversation:
    row = db.get(Conversation, conversation_id)
    if row is None or row.tenant_id != tenant.id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return row


def _turn_out(row: ConversationTurn, message: str) -> Turn:
    out = Turn(id=str(row.id), status=row.status, message=message, created_at=row.created_at)
    if row.status == "failed":
        out.error = row.error or "Something went wrong answering that. Try again."
        return out
    if row.status == "done" and row.reply:
        out.reply = Reply.model_validate(row.reply)
    return out


@router.post("/tenants/{tenant_id}/conversations", response_model=ConversationOut)
def start_conversation(
    response: Response,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    who: Principal = Depends(require_api_key),
):
    mark_stub(response)
    now = utcnow()
    row = Conversation(
        tenant_id=tenant.id,
        user_id=who.user_id,
        created_at=now,
        scenario={},
        results={},
        expires_at=now + KEEP,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return ConversationOut(id=str(row.id), created_at=row.created_at)


@router.post(
    "/tenants/{tenant_id}/conversations/{conversation_id}/turns",
    response_model=Turn,
    status_code=202,
)
def post_turn(
    conversation_id: uuid.UUID,
    body: TurnIn,
    response: Response,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
):
    mark_stub(response)
    conv = _conversation(db, tenant, conversation_id)
    reply = SAMPLE_REPLY.model_dump(mode="json", by_alias=True)
    row = ConversationTurn(
        conversation_id=conv.id,
        status="done",
        reply=reply,
        tool_calls=["get_numbers"],
        prompt_tokens=0,
        completion_tokens=0,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    _STUB_MESSAGES[row.id] = body.message
    return _turn_out(row, body.message)


@router.get(
    "/tenants/{tenant_id}/conversations/{conversation_id}/turns/{turn_id}",
    response_model=Turn,
)
def read_turn(
    conversation_id: uuid.UUID,
    turn_id: uuid.UUID,
    response: Response,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
):
    mark_stub(response)
    conv = _conversation(db, tenant, conversation_id)
    row = db.get(ConversationTurn, turn_id)
    if row is None or row.conversation_id != conv.id:
        raise HTTPException(status_code=404, detail="Turn not found")
    return _turn_out(row, _STUB_MESSAGES.get(row.id, STUB_MESSAGE_FALLBACK))
