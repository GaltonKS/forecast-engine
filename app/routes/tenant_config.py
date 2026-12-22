"""Company config for the app (mobile endpoints 3 and 4).

STUB (Task 0.1): GET returns the defaults with the company's real name; PUT
validates and echoes the body but doesn't store it yet. Task 1.2 stores it in
tenant_profiles.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..deps import get_tenant, require_service
from ..mobile_schema import METRICS, TenantConfig, TenantConfigIn
from ..models import Tenant
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])

DEFAULT_CONFIG = dict(
    accent_color=None,
    vocabulary={},
    headline_metrics=["revenue", "grossMargin", "receivables", "payables"],
    panels=["cash", "metrics", "nextSteps"],
    starter_questions=[
        "What happens to cash if sales drop 10%?",
        "Can we afford to hire someone next quarter?",
        "When could cash get tight?",
    ],
    features={},
)


def _config(tenant: Tenant, fields: dict) -> TenantConfig:
    return TenantConfig(id=str(tenant.id), name=tenant.name, **fields)


@router.get("/tenants/{tenant_id}/config", response_model=TenantConfig)
def read_config(tenant: Tenant = Depends(get_tenant)):
    return _config(tenant, DEFAULT_CONFIG)


@router.put("/tenants/{tenant_id}/config", response_model=TenantConfig,
            dependencies=[Depends(require_service)])
def update_config(body: TenantConfigIn, tenant: Tenant = Depends(get_tenant)):
    unknown = [m for m in body.headline_metrics if m not in METRICS]
    if unknown:
        raise HTTPException(status_code=422,
                            detail=f"Unknown metric: {', '.join(unknown)}. Use one of {', '.join(METRICS)}.")
    return _config(tenant, body.model_dump(exclude={"cash_safety_line"}))
