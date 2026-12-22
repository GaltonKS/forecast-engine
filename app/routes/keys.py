"""API keys (admin key only)."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..auth import hash_key, new_key
from ..deps import get_db, require_admin
from ..models import ApiKey, Tenant, utcnow

router = APIRouter(dependencies=[Depends(require_admin)])


class KeyIn(BaseModel):
    name: str = Field(min_length=1, max_length=100, description="Who uses it, e.g. 'Pilot: Acme on Fly'")
    kind: Literal["service", "tenant"]
    tenant_id: uuid.UUID | None = Field(default=None, description="Required for kind 'tenant'; must be empty for 'service'")


class KeyOut(BaseModel):
    id: uuid.UUID
    name: str
    kind: str
    tenant_id: uuid.UUID | None
    prefix: str
    created_at: datetime
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None


class NewKeyOut(KeyOut):
    key: str = Field(description="The key itself. Shown only now; store it somewhere safe.")


def _key_out(k: ApiKey) -> dict:
    return dict(id=k.id, name=k.name, kind=k.kind, tenant_id=k.tenant_id, prefix=k.prefix,
                created_at=k.created_at, last_used_at=k.last_used_at, revoked_at=k.revoked_at)


@router.post("/admin/keys", response_model=NewKeyOut, status_code=201)
def create_key(body: KeyIn, db: Session = Depends(get_db)):
    """Create a key. A 'tenant' key reaches one tenant only; a 'service' key
    reaches every tenant and can create tenants. The key is returned once."""
    if body.kind == "tenant":
        if body.tenant_id is None or db.get(Tenant, body.tenant_id) is None:
            raise HTTPException(status_code=422, detail="A tenant key needs the id of an existing tenant")
    elif body.tenant_id is not None:
        raise HTTPException(status_code=422, detail="A service key isn't tied to a tenant; leave tenant_id empty")
    key = new_key(body.kind)
    row = ApiKey(name=body.name, kind=body.kind, tenant_id=body.tenant_id, key_hash=hash_key(key), prefix=key[:12])
    db.add(row)
    db.commit()
    return NewKeyOut(**_key_out(row), key=key)


@router.get("/admin/keys", response_model=list[KeyOut])
def list_keys(tenant_id: uuid.UUID | None = None, include_revoked: bool = False, db: Session = Depends(get_db)):
    q = select(ApiKey)
    if tenant_id:
        q = q.where(ApiKey.tenant_id == tenant_id)
    if not include_revoked:
        q = q.where(ApiKey.revoked_at.is_(None))
    return [KeyOut(**_key_out(k)) for k in db.scalars(q.order_by(ApiKey.created_at))]


@router.delete("/admin/keys/{key_id}", response_model=KeyOut)
def revoke_key(key_id: uuid.UUID, db: Session = Depends(get_db)):
    """Revoke a key. It stops working immediately. Revoking twice is harmless."""
    row = db.get(ApiKey, key_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Key not found")
    if row.revoked_at is None:
        row.revoked_at = utcnow()
        db.commit()
    return KeyOut(**_key_out(row))
