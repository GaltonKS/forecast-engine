"""Register a phone for push notifications.

Only a signed-in person can add or forget a token. Tokens are stored so the
server can send; they are never returned or logged.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..auth import Principal
from ..deps import get_db, get_tenant, require_api_key
from ..mobile_schema import DeviceTokenForget, DeviceTokenIn
from ..models import DeviceToken, Tenant, utcnow
from ..push import valid_token

router = APIRouter()

NEED_SIGN_IN = "Sign in to turn on notifications."
BAD_TOKEN = "That notification token isn't valid."


def _require_user(who: Principal) -> Principal:
    if who.kind != "user" or who.user_id is None:
        raise HTTPException(status_code=403, detail=NEED_SIGN_IN)
    return who


@router.post("/tenants/{tenant_id}/device-tokens", status_code=204)
def register_device(
    body: DeviceTokenIn,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    who: Principal = Depends(require_api_key),
):
    _require_user(who)
    if not valid_token(body.token):
        raise HTTPException(status_code=422, detail=BAD_TOKEN)
    row = db.scalar(select(DeviceToken).where(DeviceToken.token == body.token))
    if row is None:
        db.add(DeviceToken(
            tenant_id=tenant.id, user_id=who.user_id, token=body.token, platform=body.platform,
        ))
    else:
        row.tenant_id = tenant.id
        row.user_id = who.user_id
        row.platform = body.platform
        row.last_seen_at = utcnow()
    db.commit()
    return Response(status_code=204)


@router.post("/tenants/{tenant_id}/device-tokens/forget", status_code=204)
def forget_device(
    body: DeviceTokenForget,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    who: Principal = Depends(require_api_key),
):
    _require_user(who)
    row = db.scalar(select(DeviceToken).where(
        DeviceToken.token == body.token, DeviceToken.user_id == who.user_id, DeviceToken.tenant_id == tenant.id,
    ))
    if row is not None:
        db.delete(row)
        db.commit()
    return Response(status_code=204)
