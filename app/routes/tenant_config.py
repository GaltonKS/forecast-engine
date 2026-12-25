"""Company config for the app (mobile endpoints 3 and 4).

GET returns the stored profile, or defaults if the company has none yet.
PUT is staff-only and writes tenant_profiles. cashSafetyLine is stored on
the profile for the cash forecast; the app never sees it on this route.
"""
from __future__ import annotations

from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..auth import Principal
from ..deps import get_db, get_tenant, require_service
from ..mobile_schema import METRICS, TenantConfig, TenantConfigIn
from ..models import Tenant, TenantProfile, utcnow

router = APIRouter()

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

CONFIG_KEYS = tuple(DEFAULT_CONFIG)


def _config(tenant: Tenant, fields: dict) -> TenantConfig:
    return TenantConfig(id=str(tenant.id), name=tenant.name, **fields)


def _fields(profile: TenantProfile | None) -> dict:
    """Stored config, with defaults filling any missing key."""
    fields = dict(DEFAULT_CONFIG)
    if profile is None:
        return fields
    stored = profile.config or {}
    for key in CONFIG_KEYS:
        if key in stored:
            fields[key] = stored[key]
    return fields


def _check_metrics(metrics: list[str]) -> None:
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise HTTPException(status_code=422,
                            detail=f"Unknown metric: {', '.join(unknown)}. Use one of {', '.join(METRICS)}.")


@router.get("/tenants/{tenant_id}/config", response_model=TenantConfig)
def read_config(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
    return _config(tenant, _fields(db.get(TenantProfile, tenant.id)))


@router.put("/tenants/{tenant_id}/config", response_model=TenantConfig)
def update_config(body: TenantConfigIn, tenant: Tenant = Depends(get_tenant),
                  db: Session = Depends(get_db),
                  _: Principal = Depends(require_service)):
    _check_metrics(body.headline_metrics)
    # Read attributes, not model_dump: CamelModel drops unset/null optionals
    # such as accentColor, and TenantConfig requires that key (as null).
    fields = {key: getattr(body, key) for key in CONFIG_KEYS}
    profile = db.get(TenantProfile, tenant.id)
    if profile is None:
        profile = TenantProfile(tenant_id=tenant.id)
        db.add(profile)
    profile.config = fields
    profile.cash_safety_line = (
        None if body.cash_safety_line is None else Decimal(str(body.cash_safety_line))
    )
    profile.updated_at = utcnow()
    db.commit()
    return _config(tenant, fields)
