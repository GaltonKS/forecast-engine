"""Turn a finished query job into the app's QueryResult.

Every number in `answer` is written by code from the engine comparison. The
model's explanation is never shown as the answer.
"""
from __future__ import annotations

from datetime import date, datetime

from engine.schema import Band, ForecastResponse, ScenarioComparison

from app.mobile_schema import ComparisonCard, ComparisonRow, Metric, MetricsCard, QueryResult, Range, RangeCard

FAILED = "Something went wrong answering that question. Try again."
UNAVAILABLE = "The assistant is temporarily unavailable. Try again shortly."
TIMEOUT = "This question took too long. Try again."
NO_DATA = "Upload your financials before asking a question."
UNSUPPORTED = "That question isn't something this forecast can answer."
NO_CASH = "Cash isn't available for this company yet. Upload month-end balances and try again."


def money(x: float) -> str:
    """Currency as a business owner reads it: $128K, $1.7M, -$42K."""
    sign = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1_000_000:
        text = f"{a / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{sign}${text}M"
    if a >= 1_000:
        return f"{sign}${a / 1_000:.0f}K"
    return f"{sign}${a:.0f}"


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _ending_cash(forecast: ForecastResponse | dict) -> tuple[date, Band] | None:
    if isinstance(forecast, dict):
        forecast = ForecastResponse.model_validate(forecast)
    if not forecast.months:
        return None
    period = _as_date(forecast.months[-1].period)
    if forecast.uncertainty and forecast.uncertainty.months:
        band = forecast.uncertainty.months[-1].cash
        if band is not None:
            return period, band
    if forecast.cash is not None:
        cash = forecast.cash.ending_cash
        return period, Band(p10=cash, p50=cash, p90=cash)
    return None


def _comparison(raw) -> ScenarioComparison | None:
    if raw is None:
        return None
    if isinstance(raw, ScenarioComparison):
        return raw
    return ScenarioComparison.model_validate(raw)


def app_result(job_result: dict) -> QueryResult:
    """Build the app result from a stored query-job payload."""
    comparison = _comparison(job_result.get("comparison"))
    if comparison is None:
        raise ValueError(NO_CASH)
    intent = (job_result.get("interpretation") or {}).get("intent")
    if intent == "baseline" or not comparison.scenarios:
        target = comparison.baseline
        baseline_end = _ending_cash(comparison.baseline)
        scenario_end = baseline_end
    else:
        target = comparison.scenarios[0].forecast
        baseline_end = _ending_cash(comparison.baseline)
        scenario_end = _ending_cash(target)
    if scenario_end is None:
        raise ValueError(NO_CASH)
    period, band = scenario_end
    month = f"{period:%B}"
    answer = (
        f"Cash most likely ends {month} at {money(band.p50)} "
        f"(likely range {money(band.p10)} to {money(band.p90)})"
    )
    if intent != "baseline" and comparison.scenarios and baseline_end is not None:
        delta = band.p50 - baseline_end[1].p50
        if abs(delta) < 500:
            answer += ", about the same as without the change."
        elif delta < 0:
            answer += f", {money(abs(delta))} less than without the change."
        else:
            answer += f", {money(delta)} more than without the change."
    else:
        answer += "."
    assumptions = list((job_result.get("interpretation") or {}).get("assumptions") or [])
    for warning in job_result.get("warnings") or []:
        if warning not in assumptions:
            assumptions.append(warning)
    return QueryResult(
        answer=answer,
        range=Range(p10=band.p10, p50=band.p50, p90=band.p90, unit="usd"),
        range_label=f"Cash at the end of {period:%B %Y}",
        assumptions=assumptions,
    )


def unsupported_error(reason: str | None) -> str:
    text = (reason or "").strip()
    if not text:
        return UNSUPPORTED
    if text[-1] not in ".!?":
        text += "."
    return text[0].upper() + text[1:]


def _range_card(result_id: str, band: dict | None, label: str | None) -> dict | None:
    if not band or band.get("p50") is None or band.get("p10") is None or band.get("p90") is None:
        return None
    card = RangeCard(
        kind="range",
        result_id=result_id,
        range=Range(p10=band["p10"], p50=band["p50"], p90=band["p90"], unit=band.get("unit") or "usd"),
        range_label=label or band.get("label") or "Cash",
    )
    return card.model_dump(mode="json", by_alias=True)


def _metrics_from_numbers(result: dict) -> dict | None:
    metrics = []
    for item in result.get("metrics") or []:
        try:
            metrics.append(Metric(
                id=item["id"], label=item["label"], value=item["value"], unit=item["unit"],
            ))
        except (KeyError, ValueError):
            continue
    if not metrics:
        return None
    return MetricsCard(kind="metrics", metrics=metrics).model_dump(mode="json", by_alias=True)


def _metrics_from_books(result: dict) -> dict | None:
    metrics = []
    for i, line in enumerate(result.get("lines") or []):
        label = line.get("account") or line.get("category") or f"Line {i + 1}"
        metrics.append(Metric(
            id=str(label).replace(" ", "_")[:40] or f"line{i}",
            label=str(label),
            value=float(line.get("value") or 0),
            unit="usd",
        ))
    if not metrics:
        return None
    return MetricsCard(kind="metrics", metrics=metrics).model_dump(mode="json", by_alias=True)


def cards_from_results(tool_results: list[dict]) -> list[dict]:
    """Build reply cards from this turn's tool results only."""
    cards: list[dict] = []
    for result in tool_results:
        if not isinstance(result, dict) or result.get("error") or not result.get("id"):
            continue
        kind = result.get("kind")
        rid = result["id"]
        if kind == "numbers":
            metrics = _metrics_from_numbers(result)
            if metrics:
                cards.append(metrics)
            cash = result.get("cash") or {}
            card = _range_card(rid, cash, cash.get("label"))
            if card:
                cards.append(card)
        elif kind == "books":
            metrics = _metrics_from_books(result)
            if metrics:
                cards.append(metrics)
        elif kind == "scenario":
            scenarios = result.get("scenarios") or []
            target = scenarios[0] if scenarios else {}
            ending = target.get("ending_cash") or result.get("baseline_ending_cash")
            label = (ending or {}).get("label")
            card = _range_card(rid, ending, label)
            if card:
                cards.append(card)
        elif kind == "comparison":
            rows = []
            for row in result.get("rows") or []:
                value = row.get("value")
                if value is None and isinstance(row.get("ending_cash"), dict):
                    value = row["ending_cash"].get("p50_money")
                if row.get("label") and value:
                    rows.append(ComparisonRow(label=row["label"], value=str(value)))
            if rows:
                cards.append(ComparisonCard(
                    kind="comparison",
                    result_ids=list(result.get("result_ids") or [rid]),
                    rows=rows,
                ).model_dump(mode="json", by_alias=True))
        elif kind == "assumptions":
            ending = (
                result.get("ending_cash")
                or result.get("ending_cash_12m")
                or result.get("baseline_ending_cash")
            )
            card = _range_card(result.get("result_id") or rid, ending, (ending or {}).get("label"))
            if card:
                cards.append(card)
    return cards


def plain_error(internal: str | None) -> str:
    """A sentence the app can show. Never the internal job error."""
    text = (internal or "").lower()
    if "timed out" in text:
        return TIMEOUT
    if "not configured" in text or "unavailable" in text or "endpoint" in text or "model" in text:
        return UNAVAILABLE
    if "no financial" in text or "no income" in text or "no data" in text:
        return NO_DATA
    if "balance" in text:
        return NO_CASH
    return FAILED
