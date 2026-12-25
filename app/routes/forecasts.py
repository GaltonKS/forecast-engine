"""Forecasts, run on request and stored."""
from __future__ import annotations

import uuid
from datetime import date, datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from engine import ForecastRequest, ForecastResponse, run_forecast

from ..auth import Principal
from ..deps import require_server, get_db, get_tenant, load_financials
from ..jobs import save_forecast
from ..models import Forecast, Tenant

router = APIRouter()


class ForecastRecord(ForecastResponse):
    id: uuid.UUID
    created_at: datetime


class ForecastSummary(BaseModel):
    id: uuid.UUID
    created_at: datetime
    engine_version: str
    horizon_months: int
    last_actual: date
    overrides: dict
    methods: dict[str, str] = {}  # line -> model used, e.g. {"revenue": "ets"}
    prompt: str | None = None  # set when the forecast came from /query


@router.post("/tenants/{tenant_id}/forecasts", response_model=ForecastRecord, status_code=201)
def create_forecast(
    body: ForecastRequest,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    _: Principal = Depends(require_server),
):
    """Run a forecast. By default each line's model is picked by backtest
    (see `models` in the response). Send overrides to model a scenario, e.g.
    {"horizon_months": 12, "overrides": {"revenue_growth": 0.02}}, or force a
    model with {"method": "ets"}."""
    monthly, balances = load_financials(db, tenant.id)
    try:
        resp = run_forecast(monthly, body, balances)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    record = save_forecast(db, tenant.id, body, resp)
    db.commit()
    return ForecastRecord(id=record.id, created_at=record.created_at, **resp.model_dump())


@router.get("/tenants/{tenant_id}/forecasts", response_model=list[ForecastSummary])
def list_forecasts(
    limit: int = 50,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
):
    rows = db.scalars(
        select(Forecast)
        .where(Forecast.tenant_id == tenant.id)
        .order_by(Forecast.created_at.desc())
        .limit(min(max(limit, 1), 200))
    )
    return [
        ForecastSummary(
            id=f.id,
            created_at=f.created_at,
            engine_version=f.engine_version,
            horizon_months=f.horizon_months,
            last_actual=f.last_actual,
            overrides=f.overrides,
            methods={k: v.get("method", "") for k, v in (f.result.get("models") or {}).items()},
            prompt=f.prompt,
        )
        for f in rows
    ]


@router.get("/tenants/{tenant_id}/forecasts/{forecast_id}", response_model=ForecastRecord)
def read_forecast(
    forecast_id: uuid.UUID,
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
):
    f = db.get(Forecast, forecast_id)
    if not f or f.tenant_id != tenant.id:
        raise HTTPException(status_code=404, detail="Forecast not found")
    return ForecastRecord(id=f.id, created_at=f.created_at, **f.result)
