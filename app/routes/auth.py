"""Sign-in, sign-out and creating users (mobile endpoints 1, 2 and 14)."""
from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DbSession

from ..auth import (
    SESSION_LENGTH,
    SESSION_PREFIX,
    Principal,
    check_sign_in,
    hash_key,
    hash_password,
    new_session_token,
    normalize_email,
    supplied_key,
)
from ..deps import get_db, get_tenant, require_service
from ..mobile_schema import Session, SignInIn, User, UserIn
from ..models import Tenant, User as UserRow, UserSession, utcnow

router = APIRouter()

MAX_FAILURES = 10
LOCKOUT = timedelta(minutes=15)
WRONG = "Check your email and password and try again."
LOCKED = "Too many attempts. Try again in 15 minutes."


def _user_out(u: UserRow) -> User:
    return User(id=str(u.id), first_name=u.first_name, email=u.email)


@router.post("/auth/sign-in", response_model=Session)
def sign_in(body: SignInIn, request: Request, db: DbSession = Depends(get_db)):
    """Exchange email and password for a session token (valid 30 days).

    A wrong password and an unknown email get the same answer. An email is
    locked for 15 minutes after 10 failed attempts, whether or not it has an
    account, so the lockout doesn't reveal that either.
    """
    counter = request.app.state.counter
    email = normalize_email(body.email)
    fail_key = f"signin:{email}"
    if counter.get(fail_key) >= MAX_FAILURES:
        raise HTTPException(status_code=429, detail=LOCKED)

    user = check_sign_in(db, email, body.password)
    if user is None:
        counter.hit(fail_key, LOCKOUT)
        raise HTTPException(status_code=401, detail=WRONG)
    counter.reset(fail_key)

    token = new_session_token()
    now = utcnow()
    row = UserSession(user_id=user.id, tenant_id=user.tenant_id, token_hash=hash_key(token),
                      prefix=token[:12], created_at=now, expires_at=now + SESSION_LENGTH)
    db.add(row)
    db.commit()
    return Session(token=token, user=_user_out(user), tenant_id=str(user.tenant_id), expires_at=row.expires_at)


@router.post("/auth/sign-out", status_code=204)
def sign_out(request: Request, db: DbSession = Depends(get_db)):
    """Revoke the session token sent with this call. Always 204, so calling it
    twice, or with a token that has already ended, is harmless."""
    token = supplied_key(request)
    if token.startswith(SESSION_PREFIX):
        row = db.scalars(select(UserSession).where(UserSession.token_hash == hash_key(token))).first()
        if row is not None and row.revoked_at is None:
            row.revoked_at = utcnow()
            db.commit()
    return Response(status_code=204)


@router.post("/tenants/{tenant_id}/users", response_model=User, status_code=201)
def create_user(body: UserIn, tenant: Tenant = Depends(get_tenant), db: DbSession = Depends(get_db),
                _: Principal = Depends(require_service)):
    """Create a person's account at this company (admin or service key only).
    Until invites exist, share the password with them by hand."""
    email = normalize_email(body.email)
    if db.scalars(select(UserRow).where(UserRow.email == email)).first() is not None:
        raise HTTPException(status_code=409, detail="That email already has an account.")
    user = UserRow(tenant_id=tenant.id, email=email, first_name=body.first_name.strip(),
                   password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # created at the same moment by another call
        db.rollback()
        raise HTTPException(status_code=409, detail="That email already has an account.")
    return _user_out(user)
