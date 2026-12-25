"""Actuals: CSV upload and the stored history."""
from __future__ import annotations

import io
from collections import defaultdict
from datetime import date
from decimal import Decimal

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from engine import load_csv
from engine.ingest import IngestError

from ..auth import Principal
from ..baseline import schedule_refresh
from ..config import Settings
from ..deps import require_server, get_db, get_settings, get_tenant, load_monthly
from ..jobs import NoData
from ..jobs import load_financials as _load_financials
from ..models import Account, Actual, Tenant

router = APIRouter()


class UploadSummary(BaseModel):
    rows_received: int
    accounts: int
    new_accounts: int
    # income statement (null if only balances have been uploaded so far)
    months_in_history: int
    history_start: date | None = None
    history_end: date | None = None
    gaps: list[str]
    # balance sheet
    balance_months: int = 0
    balances_end: date | None = None
    balance_sheet_ready: bool = False  # balances exist for the last income statement month
    note: str | None = None


class BalanceRow(BaseModel):
    period: date
    cash: float
    receivables: float
    inventory: float
    fixed_assets: float
    other_assets: float
    total_assets: float
    payables: float
    debt: float
    other_liability: float
    tax_payable: float = 0.0
    total_liabilities: float
    equity: float


class MonthlyRow(BaseModel):
    period: date
    revenue: float
    cogs: float
    opex: float
    other: float
    interest: float = 0.0
    tax: float = 0.0
    gross_profit: float
    net_income: float


@router.post("/tenants/{tenant_id}/actuals/upload", response_model=UploadSummary)
async def upload_actuals(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    tenant: Tenant = Depends(get_tenant),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _: Principal = Depends(require_server),
):
    """Upload a CSV (period, account, category, amount). Re-uploading a month
    replaces that account's amount for the month, so corrections are safe."""
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File too large")
    try:
        items = load_csv(io.BytesIO(content))
    except IngestError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if not items:
        raise HTTPException(status_code=422, detail="CSV has no rows")

    categories: dict[str, str] = {}
    totals: dict[tuple[str, date], float] = defaultdict(float)
    for it in items:
        cat = it.category.value
        if categories.setdefault(it.account, cat) != cat:
            raise HTTPException(
                status_code=422,
                detail=f"Account '{it.account}' appears with two categories in this file",
            )
        totals[(it.account, it.period)] += it.amount

    existing = {
        a.name: a
        for a in db.scalars(select(Account).where(Account.tenant_id == tenant.id))
    }
    new_accounts = 0
    for name, cat in categories.items():
        acct = existing.get(name)
        if acct is None:
            acct = Account(tenant_id=tenant.id, name=name, category=cat)
            db.add(acct)
            existing[name] = acct
            new_accounts += 1
        elif acct.category != cat:
            raise HTTPException(
                status_code=422,
                detail=f"Account '{name}' is already stored as '{acct.category}', not '{cat}'",
            )
    db.flush()

    for (name, period), amount in totals.items():
        db.merge(
            Actual(
                tenant_id=tenant.id,
                account_id=existing[name].id,
                period=period,
                amount=Decimal(str(round(amount, 2))),
            )
        )
    db.commit()

    try:
        monthly, balances = _load_financials(db, tenant.id)
    except NoData:
        monthly, balances = None, None
        from ..jobs import _items
        from engine.ingest import to_balances

        balances = to_balances(_items(db, tenant.id))
    last = monthly.index.max() if monthly is not None else None
    ready = bool(balances is not None and last is not None and last in balances.index)
    note = None
    if monthly is None:
        note = "Balances saved. Upload the income statement (revenue, cogs, opex, other) to forecast."
    elif balances is None:
        note = (f"Add month-end balances for {last:%Y-%m} (cash, receivables, payables, debt, ...) "
                "to get the balance sheet, cash flow and runway.")
    elif not ready:
        note = f"Balances end {balances.index.max():%Y-%m}; add {last:%Y-%m} to get the balance sheet and cash flow."
    if monthly is not None:
        schedule_refresh(request, background, tenant.id)
    return UploadSummary(
        rows_received=len(items),
        accounts=len(categories),
        new_accounts=new_accounts,
        months_in_history=len(monthly) if monthly is not None else 0,
        history_start=monthly.index.min().date() if monthly is not None else None,
        history_end=last.date() if last is not None else None,
        gaps=monthly.attrs.get("gaps", []) if monthly is not None else [],
        balance_months=0 if balances is None else len(balances),
        balances_end=None if balances is None else balances.index.max().date(),
        balance_sheet_ready=ready,
        note=note,
    )


@router.get("/tenants/{tenant_id}/actuals/balances", response_model=list[BalanceRow])
def balance_history(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
    """Month-end balances as uploaded, with totals. Equity is as reported."""
    from ..jobs import _items
    from engine.ingest import to_balances
    from engine.schema import ASSET_CATEGORIES, LIABILITY_CATEGORIES

    b = to_balances(_items(db, tenant.id))
    if b is None:
        return []
    return [
        BalanceRow(
            period=idx.date(), **{c: float(r[c]) for c in b.columns},
            total_assets=round(float(sum(r[c] for c in ASSET_CATEGORIES)), 2),
            total_liabilities=round(float(sum(r[c] for c in LIABILITY_CATEGORIES)), 2),
        )
        for idx, r in b.iterrows()
    ]


@router.get("/tenants/{tenant_id}/actuals/monthly", response_model=list[MonthlyRow])
def monthly_actuals(tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
    """Historical months, ready to chart next to a forecast."""
    m = load_monthly(db, tenant.id)
    return [
        MonthlyRow(
            period=idx.date(),
            revenue=r.revenue,
            cogs=r.cogs,
            opex=r.opex,
            other=r.other,
            interest=r.interest,
            tax=r.tax,
            gross_profit=round(r.revenue - r.cogs, 2),
            net_income=round(r.revenue - r.cogs - r.opex + r.other - r.interest - r.tax, 2),
        )
        for idx, r in m.iterrows()
    ]
