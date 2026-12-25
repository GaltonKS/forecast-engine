"""Stored 12-month baselines for Overview and the cash forecast.

Overview and the cash forecast read the current baseline rather than running
the engine on the request. A refresh writes a new forecast row and only then
points baseline_forecasts at it, so a failed run leaves the previous numbers
in place.
"""
from __future__ import annotations

import logging
import uuid
from calendar import monthrange
from datetime import date, datetime, timezone

from fastapi import BackgroundTasks, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from engine import ForecastRequest, ForecastResponse, run_forecast
from engine.schema import Band

from .jobs import NoData, load_financials, save_forecast
from .mobile_schema import (
    METRICS,
    AskAction,
    CashSummary,
    Forecast,
    ForecastAction,
    ForecastPoint,
    Metric,
    MetricChange,
    NextStep,
    Overview,
    Range,
    SavedAction,
    StatTile,
)
from .models import Actual, BaselineForecast, Forecast as ForecastRow, SavedIdea, Tenant, TenantProfile, utcnow
from .push import alert_cash_if_tight
from .routes.tenant_config import DEFAULT_CONFIG

log = logging.getLogger("forecast_baseline")

HORIZON_MONTHS = 12
SEED = 0
PREPARING = "Your forecast is still being prepared."
CASH_OUT_ASK = "When could cash get tight?"
HORIZON_MONTHS_OF = {"3m": 3, "6m": 6, "12m": 12}
DAYS_PER_MONTH = 30
BASELINE_REQUEST = ForecastRequest(horizon_months=HORIZON_MONTHS, seed=SEED)

REFRESH_TASK = "forecast.refresh_baseline"
REFRESH_ALL_TASK = "forecast.refresh_all_baselines"


def month_end(period: date) -> datetime:
    last = monthrange(period.year, period.month)[1]
    return datetime(period.year, period.month, last, tzinfo=timezone.utc)


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def latest_loaded_at(db: Session, tenant_id: uuid.UUID) -> datetime | None:
    return db.scalar(select(func.max(Actual.loaded_at)).where(Actual.tenant_id == tenant_id))


def refresh_baseline(db: Session, tenant_id: uuid.UUID) -> ForecastRow | None:
    """Run a 12-month baseline and, only on success, make it current.

    Returns None when the tenant has no income-statement data or the engine
    can't forecast yet (too little history). The previous baseline is kept.
    """
    try:
        monthly, balances = load_financials(db, tenant_id)
    except NoData:
        return None
    try:
        resp = run_forecast(monthly, BASELINE_REQUEST, balances)
    except ValueError as e:
        log.info("baseline for %s skipped: %s", tenant_id, e)
        return None
    except Exception:
        log.exception("baseline for %s failed", tenant_id)
        db.rollback()
        return None

    record = save_forecast(db, tenant_id, BASELINE_REQUEST, resp)
    loaded = latest_loaded_at(db, tenant_id)
    row = db.get(BaselineForecast, tenant_id)
    if row is None:
        db.add(BaselineForecast(
            tenant_id=tenant_id, forecast_id=record.id, refreshed_at=utcnow(), data_loaded_at=loaded,
        ))
    else:
        row.forecast_id = record.id
        row.refreshed_at = utcnow()
        row.data_loaded_at = loaded
    db.commit()
    alert_cash_if_tight(db, tenant_id, resp)
    return record


def refresh_baseline_task(session_factory: sessionmaker, tenant_id: uuid.UUID) -> None:
    with session_factory() as db:
        refresh_baseline(db, tenant_id)


def refresh_all_baselines(session_factory: sessionmaker) -> int:
    """Nightly: refresh every tenant that has uploaded actuals."""
    with session_factory() as db:
        tenant_ids = list(db.scalars(select(Actual.tenant_id).distinct()))
    done = 0
    for tenant_id in tenant_ids:
        with session_factory() as db:
            if refresh_baseline(db, tenant_id) is not None:
                done += 1
    return done


def schedule_refresh(request: Request, background: BackgroundTasks, tenant_id: uuid.UUID) -> None:
    """Queue a baseline refresh. In-process when there's no broker."""
    celery = request.app.state.celery
    if celery is None:
        background.add_task(refresh_baseline_task, request.app.state.SessionLocal, tenant_id)
        return
    try:
        celery.send_task(REFRESH_TASK, args=[str(tenant_id)])
    except Exception:
        log.exception("could not queue baseline refresh for %s", tenant_id)


def current_baseline(db: Session, tenant_id: uuid.UUID) -> tuple[BaselineForecast, ForecastRow, ForecastResponse]:
    row = db.get(BaselineForecast, tenant_id)
    if row is None:
        raise HTTPException(status_code=409, detail=PREPARING)
    record = db.get(ForecastRow, row.forecast_id)
    if record is None or record.tenant_id != tenant_id:
        raise HTTPException(status_code=409, detail=PREPARING)
    return row, record, ForecastResponse.model_validate(record.result)


def _cash_months(resp: ForecastResponse) -> list[tuple[date, Band]]:
    if resp.uncertainty is None:
        return []
    out = []
    for month in resp.uncertainty.months:
        if month.cash is None:
            return []
        out.append((_as_date(month.period), month.cash))
    return out


def _require_cash(resp: ForecastResponse) -> list[tuple[date, Band]]:
    months = _cash_months(resp)
    if len(months) < HORIZON_MONTHS or resp.opening_balance is None:
        raise HTTPException(status_code=409, detail=PREPARING)
    return months


def _direction(delta: float) -> str:
    if delta > 1e-9:
        return "up"
    if delta < -1e-9:
        return "down"
    return "flat"


def _change(value: float, previous: float | None, unit: str, good_when: str | None,
            period: str = "vs last month") -> MetricChange | None:
    if previous is None or good_when is None:
        return None
    delta = value - previous
    direction = _direction(delta)
    good = direction == "flat" or direction == good_when
    return MetricChange(value=round(delta, 2), unit=unit, direction=direction, good=good, period=period)


def _pct_change(current: float, previous: float | None, good_when: str) -> MetricChange | None:
    if previous is None or previous == 0:
        return None
    pct = (current - previous) / abs(previous) * 100
    direction = _direction(pct)
    good = direction == "flat" or direction == good_when
    return MetricChange(value=round(pct, 1), unit="percent", direction=direction, good=good,
                        period="vs last month")


def _metric(metric_id: str, value: float, change: MetricChange | None = None) -> Metric:
    label, unit = METRICS[metric_id]
    return Metric(id=metric_id, label=label, value=value, unit=unit, change=change)


def _starter_question(db: Session, tenant_id: uuid.UUID) -> str:
    profile = db.get(TenantProfile, tenant_id)
    questions = DEFAULT_CONFIG["starter_questions"]
    if profile and profile.config:
        stored = profile.config.get("starter_questions") or profile.config.get("starterQuestions")
        if stored:
            questions = stored
    return questions[0]


def _next_steps(db: Session, tenant: Tenant, resp: ForecastResponse) -> list[NextStep]:
    prob = 0.0 if resp.uncertainty is None or resp.uncertainty.prob_cash_out is None else resp.uncertainty.prob_cash_out
    if prob >= 0.05:
        first = NextStep(
            id="ask-cash-tight",
            title="Ask Galton",
            detail=CASH_OUT_ASK,
            action=AskAction(type="ask", question=CASH_OUT_ASK),
        )
    else:
        question = _starter_question(db, tenant.id)
        first = NextStep(
            id="ask-starter",
            title="Ask Galton",
            detail=question,
            action=AskAction(type="ask", question=question),
        )
    newest = db.scalars(
        select(SavedIdea).where(SavedIdea.tenant_id == tenant.id).order_by(SavedIdea.created_at.desc())
    ).first()
    if newest is not None:
        second = NextStep(
            id=f"saved-{newest.id}",
            title=newest.title,
            detail=newest.question,
            action=SavedAction(type="saved", saved_idea_id=str(newest.id)),
        )
    else:
        second = NextStep(
            id="forecast",
            title="See your cash forecast",
            detail="The likely range for the next 3 months.",
            action=ForecastAction(type="forecast"),
        )
    return [first, second]


def build_overview(db: Session, tenant: Tenant) -> Overview:
    _, record, resp = current_baseline(db, tenant.id)
    cash_months = _require_cash(resp)
    try:
        monthly, balances = load_financials(db, tenant.id)
    except NoData:
        raise HTTPException(status_code=409, detail=PREPARING)
    last = monthly.iloc[-1]
    prev = monthly.iloc[-2] if len(monthly) >= 2 else None

    revenue = float(last.revenue)
    prev_revenue = None if prev is None else float(prev.revenue)
    gross_margin = 0.0 if revenue == 0 else (revenue - float(last.cogs)) / revenue * 100
    prev_margin = None
    if prev is not None and float(prev.revenue) != 0:
        prev_margin = (float(prev.revenue) - float(prev.cogs)) / float(prev.revenue) * 100
    net_income = float(last.revenue - last.cogs - last.opex + last.other - last.interest - last.tax)
    prev_income = None
    if prev is not None:
        prev_income = float(prev.revenue - prev.cogs - prev.opex + prev.other - prev.interest - prev.tax)

    metrics = [
        _metric("revenue", round(revenue, 2), _pct_change(revenue, prev_revenue, "up")),
        _metric("grossMargin", round(gross_margin, 1), _change(gross_margin, prev_margin, "percent", "up")),
        _metric("netIncome", round(net_income, 2), _change(net_income, prev_income, "usd", "up")),
    ]

    if balances is not None and monthly.index.max() in balances.index:
        last_b = balances.loc[monthly.index.max()]
        prev_b = None
        if len(monthly) >= 2 and monthly.index[-2] in balances.index:
            prev_b = balances.loc[monthly.index[-2]]
        receivables = float(last_b.receivables)
        payables = float(last_b.payables)
        prev_rec = None if prev_b is None else float(prev_b.receivables)
        metrics.append(_metric("receivables", round(receivables, 2),
                               _change(receivables, prev_rec, "usd", "down")))
        metrics.append(_metric("payables", round(payables, 2)))

    runway = None if resp.uncertainty is None else resp.uncertainty.runway
    if runway is not None and runway.p50 is not None:
        metrics.append(_metric("runwayDays", float(runway.p50 * DAYS_PER_MONTH)))

    if revenue > 0 and gross_margin > 0:
        opex = float(last.opex)
        other = float(last.other)
        breakeven = (opex - other) / (gross_margin / 100)
        if breakeven > 0:
            metrics.append(_metric("breakeven", round(breakeven, 2)))

    three = cash_months[2][1]
    as_of = month_end(_as_date(resp.last_actual_period))
    return Overview(
        as_of=as_of,
        cash=CashSummary(
            today=float(resp.opening_balance.cash),
            range=Range(p10=three.p10, p50=three.p50, p90=three.p90, unit="usd"),
            horizon_label="in 3 months",
        ),
        metrics=metrics,
        next_steps=_next_steps(db, tenant, resp),
    )


def _method_lines(resp: ForecastResponse) -> list[str]:
    lines = []
    revenue = resp.models.get("revenue")
    opex = resp.models.get("opex")
    if revenue is not None:
        lines.append(f"Revenue uses the {revenue.label} model.")
    if opex is not None:
        lines.append(f"Costs use the {opex.label} model.")
    lines.append(f"Based on {resp.history_months} months of your history.")
    sims = 0 if resp.uncertainty is None else resp.uncertainty.simulations
    lines.append(f"Ran {sims:,} simulations to get the likely range.")
    return lines[:5]


def build_cash_forecast(db: Session, tenant: Tenant, horizon: str) -> Forecast:
    _, _, resp = current_baseline(db, tenant.id)
    cash_months = _require_cash(resp)
    n = HORIZON_MONTHS_OF[horizon]
    sliced = cash_months[:n]
    points = [
        ForecastPoint(date=month_end(period), p10=band.p10, p50=band.p50, p90=band.p90)
        for period, band in sliced
    ]
    lowest = min(points, key=lambda p: p.p10)
    low_month = lowest.date
    prob = 0.0 if resp.uncertainty is None or resp.uncertainty.prob_cash_out is None else resp.uncertainty.prob_cash_out
    profile = db.get(TenantProfile, tenant.id)
    safety = None if profile is None or profile.cash_safety_line is None else float(profile.cash_safety_line)
    method = _method_lines(resp)
    if len(method) < 3:
        method.append("The range comes from the company's stored baseline forecast.")
    return Forecast(
        horizon=horizon,
        as_of=month_end(_as_date(resp.last_actual_period)),
        unit="usd",
        today=float(resp.opening_balance.cash),
        most_likely=points[-1].p50,
        safety_line=safety,
        points=points,
        stats=[
            StatTile(label="Lowest likely cash", value=lowest.p10, unit="usd",
                     detail=f"{low_month:%B %Y}"),
            StatTile(label="Chance cash runs out", value=round(prob * 100, 1), unit="percent"),
        ],
        method=method,
    )
