"""Send Expo push notifications. Bodies never include prompts or figures."""
from __future__ import annotations

import logging
import os
import re
import uuid

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from engine import ForecastResponse

from .models import DeviceToken, Job, JobNotify, PushAlert, TenantProfile, utcnow

log = logging.getLogger("forecast_push")

EXPO_URL = "https://exp.host/--/api/v2/push/send"
TOKEN_RE = re.compile(r"^(ExponentPushToken|ExpoPushToken)\[[A-Za-z0-9._-]+\]$")
CASH_KIND = "cash_tight"
CASH_BODY = "Cash may drop below your safety line."
READY_BODY = "Your answer is ready."
FAILED_BODY = "We couldn't finish that question."


def valid_token(token: str) -> bool:
    return bool(TOKEN_RE.match(token))


def send_expo(messages: list[dict]) -> None:
    """POST to Expo. Tests replace this. Failures are logged without tokens."""
    if not messages:
        return
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    access = os.getenv("EXPO_ACCESS_TOKEN")
    if access:
        headers["Authorization"] = f"Bearer {access}"
    try:
        r = httpx.post(EXPO_URL, json=messages, headers=headers, timeout=10)
        r.raise_for_status()
    except Exception:
        log.exception("could not send %s push message(s)", len(messages))


def _tokens_for_users(db: Session, user_ids: list[uuid.UUID]) -> list[DeviceToken]:
    if not user_ids:
        return []
    return list(db.scalars(select(DeviceToken).where(DeviceToken.user_id.in_(user_ids))))


def _tokens_for_tenant(db: Session, tenant_id: uuid.UUID) -> list[DeviceToken]:
    return list(db.scalars(select(DeviceToken).where(DeviceToken.tenant_id == tenant_id)))


def _send(rows: list[DeviceToken], title: str, body: str, data: dict) -> None:
    send_expo([
        {"to": row.token, "title": title, "body": body, "sound": "default", "data": data}
        for row in rows
    ])


def notify_job(db: Session, job_id: uuid.UUID) -> None:
    """Tell the person who asked that their question finished. Idempotent."""
    watch = db.get(JobNotify, job_id)
    if watch is None:
        return
    job = db.get(Job, job_id)
    if job is None or job.status not in ("done", "failed"):
        return
    payload = job.result or {}
    unsupported = job.kind == "query" and job.status == "done" and (
        (payload.get("interpretation") or {}).get("intent") == "unsupported"
        or payload.get("comparison") is None
    )
    body = FAILED_BODY if job.status == "failed" or unsupported else READY_BODY
    _send(_tokens_for_users(db, [watch.user_id]), "GaltonKS", body,
          {"type": "question", "jobId": str(job.id)})
    db.delete(watch)
    db.commit()


def notify_finished_jobs(db: Session, tenant_id: uuid.UUID) -> None:
    watches = list(db.scalars(select(JobNotify).where(JobNotify.tenant_id == tenant_id)))
    for watch in watches:
        notify_job(db, watch.job_id)


def notify_job_with_factory(session_factory: sessionmaker, job_id: uuid.UUID) -> None:
    with session_factory() as db:
        notify_job(db, job_id)


def cash_is_tight(db: Session, tenant_id: uuid.UUID, resp: ForecastResponse) -> bool:
    profile = db.get(TenantProfile, tenant_id)
    if profile is None or profile.cash_safety_line is None:
        return False
    if resp.uncertainty is None:
        return False
    lows = []
    for month in resp.uncertainty.months[:3]:
        if month.cash is None:
            return False
        lows.append(month.cash.p10)
    if not lows:
        return False
    return min(lows) < float(profile.cash_safety_line)


def alert_cash_if_tight(db: Session, tenant_id: uuid.UUID, resp: ForecastResponse) -> None:
    """Notify the company once when 3-month likely cash falls below the safety
    line. Stay quiet on later refreshes until cash recovers."""
    tight = cash_is_tight(db, tenant_id, resp)
    row = db.get(PushAlert, (tenant_id, CASH_KIND))
    was_active = bool(row and row.active)
    if tight and not was_active:
        _send(_tokens_for_tenant(db, tenant_id), "GaltonKS", CASH_BODY, {"type": "cash"})
    if row is None:
        db.add(PushAlert(tenant_id=tenant_id, kind=CASH_KIND, active=tight, updated_at=utcnow()))
    else:
        row.active = tight
        row.updated_at = utcnow()
    db.commit()
