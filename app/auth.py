"""Who is calling, and which tenants they may touch.

    admin    the API_KEY environment variable: everything, including managing keys
    service  a stored key: any tenant, and creating tenants; not key management
    tenant   a stored key: its own tenant only; other tenants look like they don't exist (404)
    user     a person signed in to the app (session token): their own tenant only,
             and not the server-only routes (upload, raw jobs, /query)
    open     no API_KEY configured (local development): everything, with a warning at startup
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from fastapi import HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import ApiKey, User, UserSession, utcnow

KEY_PREFIX = {"service": "fek_svc_", "tenant": "fek_ten_"}
SESSION_PREFIX = "fes_"
SESSION_LENGTH = timedelta(days=30)
TOUCH_EVERY = timedelta(minutes=1)  # how often last_used_at is written, at most


@dataclass(frozen=True)
class Principal:
    kind: str  # admin | service | tenant | user | open
    tenant_id: uuid.UUID | None = None
    key_id: uuid.UUID | None = None
    user_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None

    @property
    def can_manage_keys(self) -> bool:
        return self.kind in ("admin", "open")

    @property
    def can_create_tenants(self) -> bool:
        return self.kind in ("admin", "service", "open")

    @property
    def is_server(self) -> bool:
        """Called with a key (or open in dev), not by a person in the app."""
        return self.kind != "user"

    def may_access(self, tenant_id: uuid.UUID) -> bool:
        if self.kind in ("tenant", "user"):
            return self.tenant_id == tenant_id
        return True


# ---------- API keys and session tokens ----------

def hash_key(key: str) -> str:
    """SHA-256: keys and tokens are long random strings, so a fast hash is enough."""
    return hashlib.sha256(key.encode()).hexdigest()


def new_key(kind: str) -> str:
    return KEY_PREFIX[kind] + secrets.token_urlsafe(32)


def new_session_token() -> str:
    return SESSION_PREFIX + secrets.token_urlsafe(32)


# ---------- passwords ----------
# scrypt from the standard library, per-user salt, parameters stored in the
# hash so they can be raised later without breaking existing passwords.

SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest)
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


# Checked against when the email is unknown, so a wrong email takes as long as
# a wrong password and the timing doesn't reveal which emails have accounts.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def check_sign_in(db: Session, email: str, password: str) -> User | None:
    user = db.scalars(select(User).where(User.email == normalize_email(email))).first()
    if user is None:
        verify_password(password, _DUMMY_HASH)
        return None
    if not verify_password(password, user.password_hash) or user.disabled_at is not None:
        return None
    return user


def normalize_email(email: str) -> str:
    return email.strip().lower()


# ---------- who is calling ----------

def supplied_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (request.headers.get("x-api-key") or "").strip()


def _aware(dt: datetime | None, like: datetime) -> datetime | None:
    if dt is not None and dt.tzinfo is None:  # SQLite returns naive datetimes
        return dt.replace(tzinfo=like.tzinfo)
    return dt


def _touch(row, db: Session, now: datetime) -> None:
    last = _aware(row.last_used_at, now)
    if last is None or now - last > TOUCH_EVERY:
        row.last_used_at = now
        db.commit()


def find_session(db: Session, token: str) -> UserSession | None:
    """The live session for a token: not revoked, not expired, user not disabled."""
    row = db.scalars(select(UserSession).where(UserSession.token_hash == hash_key(token))).first()
    if row is None or row.revoked_at is not None:
        return None
    now = utcnow()
    if _aware(row.expires_at, now) <= now:
        return None
    user = db.get(User, row.user_id)
    if user is None or user.disabled_at is not None or user.tenant_id != row.tenant_id:
        return None
    return row


def authenticate(request: Request, db: Session, admin_key: str | None) -> Principal:
    supplied = supplied_key(request)
    if supplied and admin_key and secrets.compare_digest(supplied.encode(), admin_key.encode()):
        return Principal("admin")
    if supplied.startswith(SESSION_PREFIX):
        s = find_session(db, supplied)
        if s is not None:
            _touch(s, db, utcnow())
            return Principal("user", tenant_id=s.tenant_id, user_id=s.user_id, session_id=s.id)
        # A dead session is a 401 even on an open dev server, so the app
        # notices and signs the person in again.
        raise HTTPException(status_code=401, detail="Your session has ended. Please sign in again.")
    if supplied:
        row = db.scalars(select(ApiKey).where(ApiKey.key_hash == hash_key(supplied))).first()
        if row is not None and row.revoked_at is None:
            _touch(row, db, utcnow())
            return Principal(row.kind, row.tenant_id, row.id)
    if not admin_key:
        return Principal("open")
    raise HTTPException(status_code=401, detail="Invalid or missing API key")
