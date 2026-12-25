"""Tenants (companies)."""
from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..auth import Principal
from ..deps import get_db, get_tenant, require_api_key
from ..models import Tenant

router = APIRouter()


class TenantIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class TenantOut(BaseModel):
    id: uuid.UUID
    name: str
    created_at: datetime


@router.post("/tenants", response_model=TenantOut, status_code=201)
def create_tenant(body: TenantIn, who: Principal = Depends(require_api_key), db: Session = Depends(get_db)):
    if not who.can_create_tenants:
        raise HTTPException(status_code=403, detail="Tenant keys can't create tenants")
    tenant = Tenant(name=body.name)
    db.add(tenant)
    db.commit()
    return TenantOut(id=tenant.id, name=tenant.name, created_at=tenant.created_at)


@router.get("/tenants/{tenant_id}", response_model=TenantOut)
def read_tenant(tenant: Tenant = Depends(get_tenant)):
    return TenantOut(id=tenant.id, name=tenant.name, created_at=tenant.created_at)
