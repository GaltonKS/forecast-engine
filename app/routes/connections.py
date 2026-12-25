"""Connected systems (mobile endpoint 12).

Until QuickBooks lands, the only row is the CSV uploads, with lastSync set
to the latest actuals.loaded_at. No uploads means an empty list.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..deps import get_db, get_tenant
from ..mobile_schema import Connection
from ..models import Actual, Tenant

router = APIRouter()


@router.get("/tenants/{tenant_id}/connections", response_model=list[Connection])
def list_connections(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
    last = db.scalar(select(func.max(Actual.loaded_at)).where(Actual.tenant_id == tenant.id))
    if last is None:
        return []
    return [Connection(
        id="csv", system="csv", name="Uploaded files", status="connected", last_sync=last,
    )]
