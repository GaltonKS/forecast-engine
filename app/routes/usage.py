"""The app's usage log (mobile endpoint 13).

Stores the event name, time and capped props. Never prompts or figures.
"""
from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from ..auth import Principal
from ..config import Settings
from ..deps import get_db, get_settings, get_tenant, require_api_key
from ..mobile_schema import UsageEventIn
from ..models import Tenant, UsageEvent

router = APIRouter()

HOUR = timedelta(hours=1)
LIMIT_REACHED = "Too many events. Try again later."


@router.post("/tenants/{tenant_id}/usage-events", status_code=204)
def record_event(
    body: UsageEventIn,
    request: Request,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    who: Principal = Depends(require_api_key),
):
    if any(isinstance(v, str) and len(v) > 100 for v in (body.props or {}).values()):
        raise HTTPException(status_code=422, detail="Event details must be 100 characters or fewer.")
    if who.kind != "user":
        raise HTTPException(status_code=403, detail="Sign in to record app activity.")
    counter = request.app.state.counter
    key = f"usage:{who.user_id}"
    if counter.get(key) >= settings.usage_hourly_limit:
        raise HTTPException(status_code=429, detail=LIMIT_REACHED)
    db.add(UsageEvent(
        tenant_id=tenant.id,
        user_id=who.user_id,
        name=body.name,
        at=body.at,
        props=body.props or {},
    ))
    db.commit()
    counter.hit(key, HOUR)
    return Response(status_code=204)
