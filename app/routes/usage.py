"""The app's usage log (mobile endpoint 13).

STUB (Task 0.1): validates the event and drops it. Task 1.5 stores it in
usage_events and adds the rate limit.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response

from ..deps import get_tenant
from ..mobile_schema import UsageEventIn
from ..models import Tenant
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])


@router.post("/tenants/{tenant_id}/usage-events", status_code=204)
def record_event(body: UsageEventIn, tenant: Tenant = Depends(get_tenant)):
    if any(isinstance(v, str) and len(v) > 100 for v in (body.props or {}).values()):
        raise HTTPException(status_code=422, detail="Event details must be 100 characters or fewer.")
    return Response(status_code=204)
