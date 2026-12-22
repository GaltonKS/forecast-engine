"""Overview and cash forecast (mobile endpoints 5 and 6).

STUB (Task 0.1): sample numbers. Task 1.3 serves both from the tenant's
stored baseline forecast.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ..mobile_schema import Forecast, ForecastHorizon, Overview
from ..models import Tenant
from ..deps import get_tenant
from . import _samples
from ._samples import mark_stub

router = APIRouter(dependencies=[Depends(mark_stub)])


@router.get("/tenants/{tenant_id}/overview", response_model=Overview)
def read_overview(tenant: Tenant = Depends(get_tenant)):
    return _samples.overview()


@router.get("/tenants/{tenant_id}/cash-forecast", response_model=Forecast)
def read_cash_forecast(horizon: ForecastHorizon = "3m", tenant: Tenant = Depends(get_tenant)):
    return _samples.forecast(horizon)
