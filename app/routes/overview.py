"""Overview and cash forecast (mobile endpoints 5 and 6).

Both are served from the tenant's stored 12-month baseline. Staff refresh
that baseline with POST /tenants/{id}/baseline/refresh.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..auth import Principal
from ..baseline import PREPARING, build_cash_forecast, build_overview, refresh_baseline
from ..deps import get_db, get_tenant, require_service
from ..mobile_schema import Forecast, ForecastHorizon, Overview
from ..models import BaselineForecast, Tenant

router = APIRouter()


class BaselineOut(BaseModel):
    forecast_id: uuid.UUID
    refreshed_at: datetime


@router.get("/tenants/{tenant_id}/overview", response_model=Overview)
def read_overview(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
    return build_overview(db, tenant)


@router.get("/tenants/{tenant_id}/cash-forecast", response_model=Forecast)
def read_cash_forecast(horizon: ForecastHorizon = "3m", tenant: Tenant = Depends(get_tenant),
                       db: Session = Depends(get_db)):
    return build_cash_forecast(db, tenant, horizon)


@router.post("/tenants/{tenant_id}/baseline/refresh", response_model=BaselineOut)
def refresh(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db),
            _: Principal = Depends(require_service)):
    """Run a new 12-month baseline. Admin or service key only."""
    record = refresh_baseline(db, tenant.id)
    if record is None:
        raise HTTPException(status_code=422, detail="Upload income statement history before refreshing the forecast.")
    row = db.get(BaselineForecast, tenant.id)
    if row is None:
        raise HTTPException(status_code=409, detail=PREPARING)
    return BaselineOut(forecast_id=record.id, refreshed_at=row.refreshed_at)
