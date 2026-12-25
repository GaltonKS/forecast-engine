"""Conversation tools: thin, tenant-scoped wrappers over the engine and books.

Each tool has a Pydantic argument model and returns a compact JSON object
with a short result id (`r1`, `r2`, …). Bad arguments and missing ids come
back as `{"error": "..."}` so the agent loop can correct itself; they never
raise out of `call_tool`.
"""
from __future__ import annotations

import uuid
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from engine import ForecastRequest, run_forecast
from engine.forecast import run_scenarios
from engine.schema import ForecastResponse, ScenarioRequest

from app.baseline import HORIZON_MONTHS_OF, SEED
from app.jobs import NoData, load_financials
from app.mobile_schema import METRICS
from app.models import Account, Actual, BaselineForecast, Forecast as ForecastRow, Tenant

from .answer import money
from .interpret import convert
from .prompt import build_context
from .schema import LLMAdjustment, LLMOutput, LLMOverrides, LLMScenario

SIMULATIONS = 1000
DEFAULT_HORIZON = 12
NOT_FOUND = "not found"
NO_SCENARIO = "No current scenario to change. Run a scenario first."
NO_DATA = "No financial data uploaded for this company yet."

Horizon = Literal["3m", "6m", "12m"]
Line = Literal["revenue", "cogs", "opex", "other", "capex", "debt", "equity"]
Kind = Literal["add", "pct"]
Timing = Literal["once", "monthly"]
BooksCategory = Literal[
    "revenue", "cogs", "opex", "other", "depreciation", "interest", "tax",
    "cash", "receivables", "payables", "inventory", "debt",
]


class ToolAdjustment(BaseModel):
    """One dated change. Fields the evals omit get hire-style defaults."""

    model_config = ConfigDict(extra="forbid")
    line: Line
    kind: Kind = "add"
    timing: Timing = "monthly"
    value: float
    start: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    end: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    label: str | None = Field(default=None, max_length=120)
    useful_life_months: int | None = None


class ToolOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revenue_base: float | None = None
    revenue_growth: float | None = None
    revenue_growth_annual: float | None = None
    gross_margin: float | None = None
    opex_base: float | None = None
    opex_growth: float | None = None
    opex_growth_annual: float | None = None
    other_net: float | None = None
    dso_days: float | None = None
    dio_days: float | None = None
    dpo_days: float | None = None
    capex_monthly: float | None = None
    depreciation_monthly: float | None = None
    useful_life_months: float | None = None
    interest_rate: float | None = None
    tax_rate: float | None = None


class ToolScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, max_length=60)
    overrides: ToolOverrides | None = None
    adjustments: list[ToolAdjustment] = Field(default_factory=list, max_length=20)


class GetNumbersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    horizon: Horizon | None = Field(default=None, description="Cash band horizon; default 3m")


class GetBooksDetailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: BooksCategory | None = None
    account: str | None = Field(default=None, max_length=200)
    month: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class RunScenarioArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, max_length=60)
    overrides: ToolOverrides | None = None
    adjustments: list[ToolAdjustment] | None = Field(default=None, max_length=20)
    scenarios: list[ToolScenario] | None = Field(default=None, max_length=5)
    horizon_months: int | None = Field(default=None, ge=1, le=120)


class ModifyScenarioArgs(BaseModel):
    """Partial change. Unset fields keep the stored scenario."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(default=None, max_length=60)
    start: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    end: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    value: float | None = None
    line: Line | None = None
    kind: Kind | None = None
    timing: Timing | None = None
    label: str | None = Field(default=None, max_length=120)
    overrides: ToolOverrides | None = None
    adjustments: list[ToolAdjustment] | None = Field(default=None, max_length=20)
    horizon_months: int | None = Field(default=None, ge=1, le=120)


class CompareScenariosArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result_ids: list[str] | None = Field(default=None, max_length=5)


class ExplainAssumptionsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result_id: str | None = None


class ToolState:
    """Current scenario and compact results for one conversation.

    Task 1.4 persists this. Result ids are local to the conversation, so
    another tenant's `r1` is simply missing here.
    """

    def __init__(self, tenant_id: uuid.UUID):
        self.tenant_id = tenant_id
        self.scenario: dict | None = None
        self.results: dict[str, dict] = {}
        self.current_result_id: str | None = None
        self._n = 0
        self._baseline: ForecastResponse | None = None

    def add(self, payload: dict) -> dict:
        self._n += 1
        rid = f"r{self._n}"
        out = {"id": rid, **payload}
        self.results[rid] = out
        self.current_result_id = rid
        return out

    def get(self, result_id: str | None) -> dict | None:
        if result_id is None:
            result_id = self.current_result_id
        if not result_id:
            return None
        return self.results.get(result_id)


def _err(message: str) -> dict:
    return {"error": message}


def _short_validation(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:5]:
        loc = ".".join(str(p) for p in err["loc"]) or "args"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts) or "Those arguments can't be used."


def _month(s: str) -> date:
    y, m = s.split("-")
    return date(int(y), int(m), 1)


def _ym(d: date) -> str:
    return f"{d:%Y-%m}"


def _band(p10: float, p50: float, p90: float) -> dict:
    return {
        "p10": p10, "p50": p50, "p90": p90,
        "p10_money": money(p10), "p50_money": money(p50), "p90_money": money(p90),
        "unit": "usd",
    }


def _cash_at(resp: ForecastResponse, months: int) -> dict | None:
    if resp.uncertainty is None or len(resp.uncertainty.months) < months:
        return None
    band = resp.uncertainty.months[months - 1].cash
    if band is None:
        return None
    period = resp.uncertainty.months[months - 1].period
    if not isinstance(period, date):
        period = date.fromisoformat(str(period)[:10])
    return {
        "month": _ym(period),
        "label": f"Cash at the end of {period:%B %Y}",
        **_band(band.p10, band.p50, band.p90),
    }


def _ending_cash(resp: ForecastResponse) -> dict | None:
    n = len(resp.months)
    return _cash_at(resp, n) if n else None


def _accounts(db: Session, tenant_id: uuid.UUID) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, category in db.execute(
        select(Account.name, Account.category).where(Account.tenant_id == tenant_id)
    ):
        out.setdefault(category, []).append(name)
    return out


def _load(db: Session, tenant_id: uuid.UUID):
    try:
        return load_financials(db, tenant_id)
    except NoData:
        return None


def _baseline(db: Session, tenant_id: uuid.UUID, state: ToolState, monthly, balances) -> ForecastResponse:
    if state._baseline is not None:
        return state._baseline
    row = db.get(BaselineForecast, tenant_id)
    if row is not None:
        record = db.get(ForecastRow, row.forecast_id)
        if record is not None and record.tenant_id == tenant_id:
            state._baseline = ForecastResponse.model_validate(record.result)
            return state._baseline
    resp = run_forecast(
        monthly, ForecastRequest(horizon_months=DEFAULT_HORIZON, seed=SEED, simulations=SIMULATIONS), balances
    )
    state._baseline = resp
    return resp


def _metrics(monthly, balances, resp: ForecastResponse) -> list[dict]:
    last = monthly.iloc[-1]
    revenue = float(last.revenue)
    gross_margin = 0.0 if revenue == 0 else (revenue - float(last.cogs)) / revenue * 100
    net_income = float(last.revenue - last.cogs - last.opex + last.other - last.interest - last.tax)
    rows = [
        ("revenue", round(revenue, 2)),
        ("grossMargin", round(gross_margin, 1)),
        ("netIncome", round(net_income, 2)),
    ]
    if balances is not None and monthly.index.max() in balances.index:
        last_b = balances.loc[monthly.index.max()]
        rows.append(("receivables", round(float(last_b.receivables), 2)))
        rows.append(("payables", round(float(last_b.payables), 2)))
    if revenue > 0 and gross_margin > 0:
        breakeven = (float(last.opex) - float(last.other)) / (gross_margin / 100)
        if breakeven > 0:
            rows.append(("breakeven", round(breakeven, 2)))
    out = []
    for metric_id, value in rows:
        label, unit = METRICS[metric_id]
        item = {"id": metric_id, "label": label, "value": value, "unit": unit}
        if unit == "usd":
            item["money"] = money(value)
        elif unit == "percent":
            item["percent"] = f"{value:.1f}%"
        out.append(item)
    return out


def _empty_overrides() -> dict:
    return {name: None for name in LLMOverrides.model_fields}


def _overrides_dict(overrides: ToolOverrides | None) -> dict:
    raw = _empty_overrides()
    if overrides is not None:
        raw.update(overrides.model_dump())
    return raw


def _adjustment_dict(adj: ToolAdjustment | dict) -> dict:
    if isinstance(adj, ToolAdjustment):
        raw = adj.model_dump()
    else:
        raw = dict(adj)
    line = raw["line"]
    return {
        "line": line,
        "kind": raw.get("kind") or "add",
        "timing": raw.get("timing") or "monthly",
        "value": raw["value"],
        "start": raw["start"],
        "end": raw.get("end"),
        "label": (raw.get("label") or f"{line} change")[:120],
        "useful_life_months": raw.get("useful_life_months"),
    }


def _scenario_dict(name: str | None, overrides: ToolOverrides | None, adjustments: list) -> dict:
    return {
        "name": (name or "Scenario").strip() or "Scenario",
        "overrides": _overrides_dict(overrides),
        "adjustments": [_adjustment_dict(a) for a in adjustments],
    }


def _llm_output(scenarios: list[dict], horizon_months: int | None) -> LLMOutput:
    llm_scenarios = []
    for sc in scenarios:
        llm_scenarios.append(LLMScenario(
            name=sc["name"],
            overrides=LLMOverrides(**sc["overrides"]),
            adjustments=[LLMAdjustment(**a) for a in sc["adjustments"]],
        ))
    return LLMOutput(
        intent="scenarios",
        explanation="Scenario from the conversation tools.",
        assumptions=[],
        horizon_months=horizon_months,
        scenarios=llm_scenarios,
        unsupported_reason=None,
    )


def _run_stored(db: Session, tenant_id: uuid.UUID, state: ToolState, stored: dict) -> dict:
    loaded = _load(db, tenant_id)
    if loaded is None:
        return _err(NO_DATA)
    monthly, balances = loaded
    ctx = build_context(monthly, balances, _accounts(db, tenant_id))
    try:
        interp, warnings = convert(_llm_output(stored["scenarios"], stored.get("horizon_months")), ctx, None)
    except (ValidationError, ValueError) as e:
        return _err(str(e))
    opts = dict(horizon_months=interp.horizon_months, simulations=SIMULATIONS, seed=SEED)
    if not interp.scenarios:
        return _err("That scenario doesn't change the forecast. Give an adjustment or override.")
    comparison = run_scenarios(monthly, ScenarioRequest(scenarios=interp.scenarios, **opts), balances)

    scenarios_out = []
    for sc_req, sc in zip(interp.scenarios, comparison.scenarios):
        ending = _ending_cash(sc.forecast)
        delta = None
        if sc.delta is not None and sc.delta.ending_cash is not None:
            d = sc.delta.ending_cash
            delta = {**_band(d.p10, d.p50, d.p90), "p50_money": money(d.p50)}
        scenarios_out.append({
            "name": sc.name,
            "ending_cash": ending,
            "delta_ending_cash": delta,
            "adjustments": [
                {
                    "line": a.line, "kind": a.kind, "value": a.value,
                    "start": _ym(a.start), "end": None if a.end is None else _ym(a.end),
                    "label": a.label,
                }
                for a in sc_req.adjustments
            ],
            "overrides": sc_req.overrides.model_dump(exclude_none=True),
        })
    engine_warnings = sorted(
        {w for sc in comparison.scenarios for w in sc.forecast.warnings} | set(comparison.baseline.warnings)
    )
    state.scenario = stored
    return state.add({
        "kind": "scenario",
        "horizon_months": interp.horizon_months,
        "warnings": warnings + engine_warnings,
        "baseline_ending_cash": _ending_cash(comparison.baseline),
        "scenarios": scenarios_out,
        "scenario": stored,
        "drivers": {k: round(v, 6) if isinstance(v, float) else v for k, v in ctx.drivers.items()},
    })


def get_numbers(db: Session, tenant_id: uuid.UUID, state: ToolState, args: GetNumbersArgs) -> dict:
    loaded = _load(db, tenant_id)
    if loaded is None:
        return _err(NO_DATA)
    monthly, balances = loaded
    resp = _baseline(db, tenant_id, state, monthly, balances)
    horizon = args.horizon or "3m"
    cash_today = None if resp.opening_balance is None else float(resp.opening_balance.cash)
    out = {
        "kind": "numbers",
        "horizon": horizon,
        "cash_today": cash_today,
        "cash_today_money": None if cash_today is None else money(cash_today),
        "metrics": _metrics(monthly, balances, resp),
        "cash": _cash_at(resp, HORIZON_MONTHS_OF[horizon]),
        "ending_cash_12m": _ending_cash(resp),
        "last_actual": _ym(resp.last_actual_period if isinstance(resp.last_actual_period, date)
                           else date.fromisoformat(str(resp.last_actual_period)[:10])),
    }
    runway = None if resp.uncertainty is None else resp.uncertainty.runway
    if runway is not None and runway.p50 is not None:
        out["runway_months"] = runway.p50
    elif resp.cash is not None and resp.cash.runway_months is not None:
        out["runway_months"] = resp.cash.runway_months
    else:
        out["runway_months"] = len(resp.months)  # cash stays positive through the horizon
    return state.add(out)


def get_books_detail(db: Session, tenant_id: uuid.UUID, state: ToolState, args: GetBooksDetailArgs) -> dict:
    if db.get(Tenant, tenant_id) is None:
        return _err(NOT_FOUND)
    rows = db.execute(
        select(Actual.period, Actual.amount, Account.name, Account.category)
        .join(Account, Account.id == Actual.account_id)
        .where(Actual.tenant_id == tenant_id)
        .order_by(Actual.period, Account.name)
    ).all()
    if not rows:
        return _err(NO_DATA)
    last = max(period for period, *_ in rows)
    month = last if args.month is None else _month(args.month)
    picked = [(p, float(amount), name, category) for p, amount, name, category in rows if p == month]
    if args.account:
        needle = args.account.strip().lower()
        picked = [r for r in picked if r[2].lower() == needle]
        if not picked:
            return _err(f"No account named {args.account} in {_ym(month)}.")
    if args.category:
        picked = [r for r in picked if r[3] == args.category]
        if not picked:
            return _err(f"No {args.category} lines in {_ym(month)}.")
    if not args.account and not args.category:
        # Compact last-month snapshot: category totals plus cash-side balances.
        totals: dict[str, float] = {}
        for _, amount, _, category in picked:
            totals[category] = totals.get(category, 0.0) + amount
        lines = [
            {"category": cat, "value": round(val, 2),
             "money": money(val) if cat != "grossMargin" else None}
            for cat, val in sorted(totals.items())
        ]
    else:
        lines = [
            {"account": name, "category": category, "value": round(amount, 2), "money": money(amount)}
            for _, amount, name, category in picked
        ]
    total = round(sum(line["value"] for line in lines), 2)
    return state.add({
        "kind": "books",
        "month": _ym(month),
        "category": args.category,
        "account": args.account,
        "lines": lines,
        "total": total,
        "total_money": money(total),
    })


def run_scenario(db: Session, tenant_id: uuid.UUID, state: ToolState, args: RunScenarioArgs) -> dict:
    if args.scenarios:
        stored_scenarios = [
            _scenario_dict(sc.name, sc.overrides, sc.adjustments) for sc in args.scenarios
        ]
    else:
        adjustments = args.adjustments or []
        overrides = args.overrides
        if not adjustments and (overrides is None or not overrides.model_dump(exclude_none=True)):
            return _err("Give at least one adjustment or override.")
        stored_scenarios = [_scenario_dict(args.name, overrides, adjustments)]
    stored = {"horizon_months": args.horizon_months or DEFAULT_HORIZON, "scenarios": stored_scenarios}
    return _run_stored(db, tenant_id, state, stored)


def _apply_modify(stored: dict, args: ModifyScenarioArgs) -> dict | str:
    scenarios = [dict(sc, adjustments=[dict(a) for a in sc["adjustments"]], overrides=dict(sc["overrides"]))
                 for sc in stored["scenarios"]]
    if args.adjustments is not None:
        if len(scenarios) != 1:
            return "This conversation has more than one scenario; pass the full scenarios with run_scenario."
        scenarios[0]["adjustments"] = [_adjustment_dict(a) for a in args.adjustments]
    changed = False
    for sc in scenarios:
        if args.name and len(scenarios) == 1:
            sc["name"] = args.name
            changed = True
        if args.overrides is not None:
            merged = dict(sc["overrides"])
            merged.update(args.overrides.model_dump(exclude_unset=True))
            sc["overrides"] = merged
            changed = True
        for adj in sc["adjustments"]:
            if args.start is not None:
                adj["start"] = args.start
                changed = True
            if args.end is not None:
                adj["end"] = args.end
                changed = True
            if args.value is not None:
                adj["value"] = args.value
                changed = True
            if args.line is not None:
                adj["line"] = args.line
                changed = True
            if args.kind is not None:
                adj["kind"] = args.kind
                changed = True
            if args.timing is not None:
                adj["timing"] = args.timing
                changed = True
            if args.label is not None:
                adj["label"] = args.label
                changed = True
    if args.adjustments is not None:
        changed = True
    horizon = stored.get("horizon_months") or DEFAULT_HORIZON
    if args.horizon_months is not None:
        horizon = args.horizon_months
        changed = True
    if not changed:
        return "Give at least one field to change, such as start or value."
    return {"horizon_months": horizon, "scenarios": scenarios}


def modify_scenario(db: Session, tenant_id: uuid.UUID, state: ToolState, args: ModifyScenarioArgs) -> dict:
    if not state.scenario:
        return _err(NO_SCENARIO)
    updated = _apply_modify(state.scenario, args)
    if isinstance(updated, str):
        return _err(updated)
    return _run_stored(db, tenant_id, state, updated)


def _lookup(state: ToolState, result_id: str) -> dict | None:
    return state.results.get(result_id)


def compare_scenarios(db: Session, tenant_id: uuid.UUID, state: ToolState, args: CompareScenariosArgs) -> dict:
    ids = list(args.result_ids or [])
    if ids:
        found = []
        for rid in ids:
            row = _lookup(state, rid)
            if row is None:
                return _err(NOT_FOUND)
            found.append(row)
    else:
        found = [r for r in state.results.values() if r.get("kind") == "scenario"]
        if not found:
            return _err("No scenario results to compare. Run a scenario first.")
        found = found[-2:] if len(found) >= 2 else found[-1:]

    rows = []
    result_ids = []
    for item in found:
        result_ids.append(item["id"])
        if item.get("kind") != "scenario":
            return _err("compare_scenarios needs scenario result ids.")
        base = item.get("baseline_ending_cash") or {}
        if not item.get("scenarios"):
            rows.append({
                "label": "Baseline",
                "result_id": item["id"],
                "ending_cash": base,
                "value": base.get("p50_money"),
            })
            continue
        for sc in item["scenarios"]:
            ending = sc.get("ending_cash") or {}
            rows.append({
                "label": sc["name"],
                "result_id": item["id"],
                "ending_cash": ending,
                "delta_ending_cash": sc.get("delta_ending_cash"),
                "value": ending.get("p50_money"),
            })
        if base:
            rows.append({
                "label": "Baseline",
                "result_id": item["id"],
                "ending_cash": base,
                "value": base.get("p50_money"),
            })
    return state.add({
        "kind": "comparison",
        "result_ids": result_ids,
        "rows": rows,
    })


def explain_assumptions(db: Session, tenant_id: uuid.UUID, state: ToolState, args: ExplainAssumptionsArgs) -> dict:
    if args.result_id is not None:
        item = _lookup(state, args.result_id)
        if item is None:
            return _err(NOT_FOUND)
    else:
        item = state.get(None)
        if item is None:
            # Fall back to the stored baseline drivers when nothing has been run.
            loaded = _load(db, tenant_id)
            if loaded is None:
                return _err(NO_DATA)
            monthly, balances = loaded
            ctx = build_context(monthly, balances, _accounts(db, tenant_id))
            resp = _baseline(db, tenant_id, state, monthly, balances)
            return state.add({
                "kind": "assumptions",
                "result_id": None,
                "drivers": {k: round(v, 6) if isinstance(v, float) else v for k, v in ctx.drivers.items()},
                "adjustments": [],
                "warnings": list(resp.warnings),
                "ending_cash_12m": _ending_cash(resp),
                "cash_today": None if resp.opening_balance is None else float(resp.opening_balance.cash),
            })
    adjustments = []
    if item.get("kind") == "scenario":
        for sc in item.get("scenarios") or []:
            adjustments.extend(sc.get("adjustments") or [])
        if not adjustments and state.scenario:
            for sc in state.scenario.get("scenarios") or []:
                adjustments.extend(sc.get("adjustments") or [])
    return state.add({
        "kind": "assumptions",
        "result_id": item["id"],
        "drivers": item.get("drivers") or {},
        "adjustments": adjustments,
        "warnings": item.get("warnings") or [],
        "ending_cash": (item.get("scenarios") or [{}])[0].get("ending_cash") if item.get("scenarios") else item.get("ending_cash_12m") or item.get("cash"),
        "baseline_ending_cash": item.get("baseline_ending_cash"),
        "cash_today": item.get("cash_today"),
    })


ARG_MODELS: dict[str, type[BaseModel]] = {
    "get_numbers": GetNumbersArgs,
    "get_books_detail": GetBooksDetailArgs,
    "run_scenario": RunScenarioArgs,
    "modify_scenario": ModifyScenarioArgs,
    "compare_scenarios": CompareScenariosArgs,
    "explain_assumptions": ExplainAssumptionsArgs,
}

HANDLERS = {
    "get_numbers": get_numbers,
    "get_books_detail": get_books_detail,
    "run_scenario": run_scenario,
    "modify_scenario": modify_scenario,
    "compare_scenarios": compare_scenarios,
    "explain_assumptions": explain_assumptions,
}

TOOL_DESCRIPTIONS = {
    "get_numbers": "Headline metrics, cash today, and the cash band at a horizon.",
    "get_books_detail": "Monthly books lines by category or account, including receivables and payables.",
    "run_scenario": "Run one or more scenarios (overrides and dated adjustments) and store them as current.",
    "modify_scenario": "Change the current scenario (for example start month or amount) and rerun it.",
    "compare_scenarios": "Compare stored scenario results by id, or the latest scenarios if ids are omitted.",
    "explain_assumptions": "Drivers, adjustments and warnings behind a stored result.",
}


def tool_schemas() -> list[dict]:
    """JSON schemas for the model, one per tool."""
    return [
        {
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "parameters": model.model_json_schema(),
        }
        for name, model in ARG_MODELS.items()
    ]


def call_tool(
    db: Session,
    tenant_id: uuid.UUID,
    state: ToolState,
    name: str,
    args: dict[str, Any] | None = None,
) -> dict:
    """Run one tool. Always returns a dict; never raises to the caller."""
    try:
        if state.tenant_id != tenant_id:
            return _err(NOT_FOUND)
        handler = HANDLERS.get(name)
        model = ARG_MODELS.get(name)
        if handler is None or model is None:
            return _err(f"Unknown tool {name}.")
        try:
            parsed = model.model_validate(args or {})
        except ValidationError as e:
            return _err(_short_validation(e))
        result = handler(db, tenant_id, state, parsed)
        if not isinstance(result, dict):
            return _err("The tool returned an unusable result.")
        return result
    except Exception:
        return _err("That tool call couldn't be completed. Try simpler arguments.")


__all__ = [
    "ToolState",
    "call_tool",
    "tool_schemas",
    "ARG_MODELS",
    "NOT_FOUND",
]
