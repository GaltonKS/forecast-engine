"""Sign-in, sign-out and creating users (mobile endpoints 1, 2 and 14).

STUB (Task 0.1): sample answers only. Task 1.1 makes these real. The sample
token does not authenticate anything.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Response

from ..deps import get_tenant, require_service
from ..mobile_schema import Session, SignInIn, User, UserIn
from ..models import Tenant
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])


@router.post("/auth/sign-in", response_model=Session)
def sign_in(body: SignInIn):
    """Exchange email and password for a session token."""
    return Session(
        token="fes_stub_not_a_real_token",
        user=User(id=str(uuid.UUID(int=1)), first_name="Sam", email=body.email.strip().lower()),
        tenant_id=str(uuid.UUID(int=0)),
        expires_at=datetime.now(timezone.utc) + timedelta(days=30),
    )


@router.post("/auth/sign-out", status_code=204)
def sign_out():
    """Revoke the session token used for this call. Calling it twice is harmless."""
    return Response(status_code=204)


@router.post("/tenants/{tenant_id}/users", response_model=User, status_code=201,
             dependencies=[Depends(require_service)])
def create_user(body: UserIn, tenant: Tenant = Depends(get_tenant)):
    """Create a person's account at this company (admin or service key only)."""
    return User(id=str(uuid.uuid4()), first_name=body.first_name, email=body.email.strip().lower())
