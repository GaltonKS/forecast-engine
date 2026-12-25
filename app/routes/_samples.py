"""Sample data for the mobile API stubs (Task 0.1).

Every stub route answers with an X-Stub: true header. Each Wave 1 task
replaces its routes' use of this module with real data; delete the module
when nothing imports it.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import Response

from ..mobile_schema import (
    AskAction,
    CashSummary,
    Forecast,
    ForecastAction,
    ForecastPoint,
    Metric,
    MetricChange,
    NextStep,
    Overview,
    QueryJob,
    QueryResult,
    Range,
    SavedIdea,
    StatTile,
)

AS_OF = datetime(2026, 11, 30, tzinfo=timezone.utc)
TODAY_CASH = 182_000.0


def mark_stub(response: Response) -> None:
    """Dependency: tells the caller this answer is sample data."""
    response.headers["X-Stub"] = "true"


def _month_end(n: int) -> datetime:
    """The last day of the month n months after AS_OF."""
    y, m = AS_OF.year, AS_OF.month + n + 1
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return datetime(y, m, 1, tzinfo=timezone.utc) - timedelta(days=1)


def cash_points(months: int) -> list[ForecastPoint]:
    points = []
    for i in range(1, months + 1):
        p50 = TODAY_CASH - 9_000 * i
        spread = 12_000 * i ** 0.8
        points.append(ForecastPoint(date=_month_end(i), p10=round(p50 - spread), p50=round(p50),
                                    p90=round(p50 + spread)))
    return points


def forecast(horizon: str, safety_line: float | None = 50_000.0) -> Forecast:
    months = int(horizon.rstrip("m"))
    pts = cash_points(months)
    low = min(pts, key=lambda p: p.p10)
    return Forecast(
        horizon=horizon, as_of=AS_OF, unit="usd", today=TODAY_CASH, most_likely=pts[-1].p50,
        safety_line=safety_line, points=pts,
        stats=[
            StatTile(label="Lowest likely cash", value=low.p10, unit="usd", detail=f"{low.date:%B %Y}"),
            StatTile(label="Chance cash runs out", value=2.0, unit="percent"),
        ],
        method=[
            "Revenue follows its recent trend and seasonal pattern.",
            "Costs follow their recent average.",
            "Based on 24 months of your history.",
            "Ran 2,000 simulations to get the likely range.",
        ],
    )


def overview() -> Overview:
    end = cash_points(3)[-1]
    return Overview(
        as_of=AS_OF,
        cash=CashSummary(today=TODAY_CASH, range=Range(p10=end.p10, p50=end.p50, p90=end.p90, unit="usd"),
                         horizon_label="in 3 months"),
        metrics=[
            Metric(id="revenue", label="Revenue", value=96_400, unit="usd",
                   change=MetricChange(value=4.2, unit="percent", direction="up", good=True, period="vs last month")),
            Metric(id="grossMargin", label="Gross margin", value=41.5, unit="percent",
                   change=MetricChange(value=0.8, unit="percent", direction="down", good=False, period="vs last month")),
            Metric(id="netIncome", label="Net income", value=7_900, unit="usd",
                   change=MetricChange(value=1_200, unit="usd", direction="up", good=True, period="vs last month")),
            Metric(id="receivables", label="Owed to you", value=54_300, unit="usd",
                   change=MetricChange(value=3_100, unit="usd", direction="down", good=True, period="vs last month")),
            Metric(id="payables", label="You owe", value=31_800, unit="usd"),
            Metric(id="breakeven", label="Breakeven revenue", value=84_000, unit="usd"),
        ],
        next_steps=[
            NextStep(id="ask-starter", title="Ask Galton", detail="What happens to cash if sales drop 10%?",
                     action=AskAction(type="ask", question="What happens to cash if sales drop 10%?")),
            NextStep(id="forecast", title="See your cash forecast", detail="The likely range for the next 3 months.",
                     action=ForecastAction(type="forecast")),
        ],
    )


def query_result() -> QueryResult:
    return QueryResult(
        answer=("Cash most likely ends February 2027 at $128K (likely range $96K to $161K), "
                "$27K less than without the change."),
        range=Range(p10=96_000, p50=128_000, p90=161_000, unit="usd"),
        range_label="Cash at the end of February 2027",
        assumptions=["Two new hires start in January at $6,750 a month each.",
                     "Everything else follows your recent trend."],
    )


def query_job(job_id: str, question: str = "What if we hire two people in January?",
              status: str = "done") -> QueryJob:
    return QueryJob(id=job_id, status=status, question=question, created_at=datetime.now(timezone.utc),
                    result=query_result() if status == "done" else None)


def saved_idea(idea_id: str | None = None, title: str | None = None) -> SavedIdea:
    q = "What if we hire two people in January?"
    return SavedIdea(id=idea_id or str(uuid.UUID(int=1)), title=title or q, question=q,
                     created_at=AS_OF, result=query_result())
