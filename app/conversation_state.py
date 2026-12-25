"""Conversation state for retention Option A.

The server keeps the conversation id, tenant, user, current scenario, and
tool results for 30 days. The owner's message and history travel on the turn
job so the worker can run, and are not written onto the conversation tables.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from llm.answer import plain_error

from .mobile_schema import Reply, Turn
from .models import Conversation, ConversationTurn, Job, Tenant, utcnow

KEEP = timedelta(days=30)
MISSING_CONVERSATION = "Conversation not found"
MISSING_TURN = "Turn not found"
FAILED = "Something went wrong answering that. Try again."
PURGE_TASK = "forecast.purge_expired_conversations"


def aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def start_conversation(db: Session, tenant: Tenant, user_id: uuid.UUID | None) -> Conversation:
    now = utcnow()
    row = Conversation(
        tenant_id=tenant.id,
        user_id=user_id,
        created_at=now,
        scenario={},
        results={},
        expires_at=now + KEEP,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_conversation(db: Session, tenant: Tenant, conversation_id: uuid.UUID) -> Conversation:
    row = db.get(Conversation, conversation_id)
    if row is None or row.tenant_id != tenant.id or aware(row.expires_at) <= utcnow():
        raise HTTPException(status_code=404, detail=MISSING_CONVERSATION)
    return row


def create_turn(db: Session, conversation: Conversation) -> ConversationTurn:
    row = ConversationTurn(conversation_id=conversation.id, status="queued")
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def job_request(
    conversation: Conversation,
    turn: ConversationTurn,
    message: str,
    history: list[dict] | None,
) -> dict:
    """Payload the worker needs. Message and history stay on the job only."""
    return {
        "conversation_id": str(conversation.id),
        "turn_id": str(turn.id),
        "message": message,
        "history": history or [],
        "scenario": conversation.scenario or {},
        "results": conversation.results or {},
    }


def save_finished_turn(db: Session, tenant_id: uuid.UUID, req: dict, payload: dict) -> None:
    turn_id = req.get("turn_id")
    conversation_id = req.get("conversation_id")
    if not turn_id or not conversation_id:
        return
    conv = db.get(Conversation, uuid.UUID(str(conversation_id)))
    row = db.get(ConversationTurn, uuid.UUID(str(turn_id)))
    if conv is None or conv.tenant_id != tenant_id or row is None or row.conversation_id != conv.id:
        return
    row.status = "done"
    row.reply = payload["reply"]
    row.error = None
    row.tool_calls = payload["tool_calls"]
    row.prompt_tokens = payload["prompt_tokens"]
    row.completion_tokens = payload["completion_tokens"]
    conv.scenario = payload.get("scenario") or {}
    conv.results = payload.get("results") or {}
    db.flush()


def fail_turn(db: Session, tenant_id: uuid.UUID, req: dict, error: str | None) -> None:
    turn_id = req.get("turn_id")
    conversation_id = req.get("conversation_id")
    if not turn_id or not conversation_id:
        return
    conv = db.get(Conversation, uuid.UUID(str(conversation_id)))
    row = db.get(ConversationTurn, uuid.UUID(str(turn_id)))
    if conv is None or conv.tenant_id != tenant_id or row is None or row.conversation_id != conv.id:
        return
    if row.status in ("done", "failed"):
        return
    row.status = "failed"
    row.error = plain_error(error) if error else FAILED
    db.flush()


def sync_turn(db: Session, turn: ConversationTurn, job: Job | None) -> None:
    """Copy job progress onto the turn so a poll always reaches done or failed."""
    if job is None or turn.status in ("done", "failed"):
        return
    if job.status == "running" and turn.status == "queued":
        turn.status = "running"
        db.commit()
        return
    if job.status == "failed":
        turn.status = "failed"
        turn.error = plain_error(job.error)
        db.commit()
        return
    if job.status == "done" and job.result:
        save_finished_turn(db, job.tenant_id, job.request or {}, job.result)
        db.commit()


def turn_out(turn: ConversationTurn, message: str) -> Turn:
    out = Turn(id=str(turn.id), status=turn.status, message=message, created_at=turn.created_at)
    if turn.status == "failed":
        out.error = turn.error or FAILED
        return out
    if turn.status == "done" and turn.reply:
        out.reply = Reply.model_validate(turn.reply)
    return out


def purge_expired_conversations(session_factory: sessionmaker) -> int:
    """Delete conversations past expires_at, and their turns."""
    now = utcnow()
    with session_factory() as db:
        rows = list(db.scalars(select(Conversation)))
        expired = [row.id for row in rows if aware(row.expires_at) <= now]
        if not expired:
            return 0
        db.execute(delete(ConversationTurn).where(ConversationTurn.conversation_id.in_(expired)))
        db.execute(delete(Conversation).where(Conversation.id.in_(expired)))
        db.commit()
        return len(expired)
