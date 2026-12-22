"""Connected systems (mobile endpoint 12).

STUB (Task 0.1): one sample CSV row. Task 1.5 reports the real latest upload.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ..deps import get_tenant
from ..mobile_schema import Connection
from ..models import Tenant
from . import _samples
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])


@router.get("/tenants/{tenant_id}/connections", response_model=list[Connection])
def list_connections(tenant: Tenant = Depends(get_tenant)):
    return [Connection(id="csv", system="csv", name="Uploaded files", status="connected", last_sync=_samples.AS_OF)]
