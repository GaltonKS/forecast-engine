"""Response and request models for the mobile app API.

These match `src/types/index.ts` in GaltonKS/mobileApp field for field, in
camelCase. Python code uses snake_case names; the JSON uses the camelCase
aliases. Change these only together with the app's types.

Optional fields the app types mark with `?` are left out of the JSON when
unset; fields typed `T | null` in the app (accentColor, safetyLine, lastSync)
are always sent, possibly null. CamelModel does this.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, StringConstraints, model_serializer
from pydantic.alias_generators import to_camel


def iso(dt: datetime) -> str:
    """ISO 8601 in UTC with a Z, e.g. 2026-12-04T17:00:00Z. Naive datetimes
    (SQLite returns them) are taken as UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


UtcDateTime = Annotated[datetime, PlainSerializer(iso, return_type=str, when_used="json")]

Unit = Literal["usd", "percent", "days", "count"]
PanelId = Literal["cash", "metrics", "nextSteps"]
ChangeDirection = Literal["up", "down", "flat"]
ForecastHorizon = Literal["3m", "6m", "12m"]
QueryJobStatus = Literal["queued", "running", "done", "failed"]
ConnectionStatus = Literal["connected", "syncing", "needs_attention", "not_connected"]
UsageEventName = Literal[
    "app_opened",
    "signed_in",
    "signed_out",
    "screen_viewed",
    "question_asked",
    "answer_shown",
    "idea_saved",
    "saved_idea_opened",
    "forecast_viewed",
]


class CamelModel(BaseModel):
    """camelCase in JSON, snake_case in Python. Use UtcDateTime for times.

    A field with default None is optional (`?` in the app's types) and is left
    out of the output when unset. A required field typed `X | None` (`X | null`
    in the app) is always sent, as null if need be.
    """

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")

    @model_serializer(mode="wrap")
    def _omit_unset_optionals(self, handler, info):
        data = handler(self)
        if isinstance(data, dict):
            for name, f in type(self).model_fields.items():
                if not f.is_required() and f.default is None and getattr(self, name) is None:
                    data.pop(f.alias if info.by_alias and f.alias else name, None)
        return data


class Range(CamelModel):
    p10: float
    p50: float
    p90: float
    unit: Unit


# ---- Auth ----

class User(CamelModel):
    id: str
    first_name: str
    email: str


class Session(CamelModel):
    token: str
    user: User
    tenant_id: str
    expires_at: UtcDateTime


# Emails are trimmed and lowercased; passwords are taken exactly as typed.
Email = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=3, max_length=320)]


class SignInIn(CamelModel):
    email: Email
    password: str = Field(min_length=1, max_length=200)


class UserIn(CamelModel):
    email: Annotated[Email, StringConstraints(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]
    first_name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=12, max_length=200)


# ---- Tenant config ----

class TenantConfig(CamelModel):
    id: str
    name: str
    accent_color: str | None
    vocabulary: dict[str, str]
    headline_metrics: list[str]
    panels: list[PanelId]
    starter_questions: list[str]
    features: dict[str, bool]


class TenantConfigIn(CamelModel):
    """Body of PUT /tenants/{id}/config. id comes from the path and name from
    the tenant record, so neither is sent. cashSafetyLine isn't shown to the
    app; it feeds the cash forecast's safetyLine."""

    accent_color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    vocabulary: dict[str, str] = {}
    headline_metrics: list[str]
    panels: list[PanelId]
    starter_questions: list[str] = Field(max_length=10)
    features: dict[str, bool] = {}
    cash_safety_line: float | None = None


# ---- Overview ----

class MetricChange(CamelModel):
    value: float
    unit: Unit
    direction: ChangeDirection
    good: bool
    period: str


class Metric(CamelModel):
    id: str
    label: str
    value: float
    unit: Unit
    change: MetricChange | None = None
    range: Range | None = None


class AskAction(CamelModel):
    type: Literal["ask"]
    question: str


class SavedAction(CamelModel):
    type: Literal["saved"]
    saved_idea_id: str


class ForecastAction(CamelModel):
    type: Literal["forecast"]


NextStepAction = Annotated[Union[AskAction, SavedAction, ForecastAction], Field(discriminator="type")]


class NextStep(CamelModel):
    id: str
    title: str
    detail: str
    action: NextStepAction


class CashSummary(CamelModel):
    today: float
    range: Range
    horizon_label: str


class Overview(CamelModel):
    as_of: UtcDateTime
    cash: CashSummary
    metrics: list[Metric]
    next_steps: list[NextStep]


# ---- Cash forecast ----

class ForecastPoint(CamelModel):
    date: UtcDateTime
    p10: float
    p50: float
    p90: float


class StatTile(CamelModel):
    label: str
    value: float
    unit: Unit
    detail: str | None = None


class Forecast(CamelModel):
    horizon: ForecastHorizon
    as_of: UtcDateTime
    unit: Unit
    today: float
    most_likely: float
    safety_line: float | None
    points: list[ForecastPoint]
    stats: list[StatTile]
    method: list[str]


# ---- Questions ----

class QueryResult(CamelModel):
    answer: str
    range: Range
    range_label: str
    assumptions: list[str]


class QuestionIn(CamelModel):
    question: str = Field(min_length=1, max_length=500)


class QueryJob(CamelModel):
    id: str
    status: QueryJobStatus
    question: str
    created_at: UtcDateTime
    result: QueryResult | None = None
    error: str | None = None


# ---- Saved ideas ----

class SavedIdea(CamelModel):
    id: str
    title: str
    question: str
    created_at: UtcDateTime
    result: QueryResult


class SaveIdeaIn(CamelModel):
    """The server copies the question and result from the finished job; it
    never stores numbers the client sends."""

    job_id: str
    title: str | None = Field(default=None, max_length=200)


# ---- Connections ----

class Connection(CamelModel):
    id: str
    system: Literal["quickbooks", "csv"]
    name: str
    status: ConnectionStatus
    last_sync: UtcDateTime | None
    message: str | None = None


# ---- Usage events ----

class UsageEventIn(CamelModel):
    name: UsageEventName
    at: UtcDateTime
    props: dict[str, str | int | float | bool] | None = Field(default=None, max_length=10)


# ---- Conversations (docs/conversation-plan.md, endpoints C1 to C3) ----

TurnStatus = Literal["queued", "running", "done", "failed"]


class Conversation(CamelModel):
    id: str
    created_at: UtcDateTime


class HistoryMessage(CamelModel):
    """One prior message the app sends back under retention Option A."""

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=4000)


class TurnIn(CamelModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] | None = Field(default=None, max_length=12)


class RangeCard(CamelModel):
    kind: Literal["range"]
    result_id: str
    range: Range
    range_label: str


class ComparisonRow(CamelModel):
    label: str
    value: str


class ComparisonCard(CamelModel):
    kind: Literal["comparison"]
    result_ids: list[str]
    rows: list[ComparisonRow]


class MetricsCard(CamelModel):
    kind: Literal["metrics"]
    metrics: list[Metric]


Card = Annotated[Union[RangeCard, ComparisonCard, MetricsCard], Field(discriminator="kind")]


class Reply(CamelModel):
    text: str
    cards: list[Card]
    suggestions: list[str] = Field(default_factory=list, max_length=3)


class Turn(CamelModel):
    id: str
    status: TurnStatus
    message: str
    created_at: UtcDateTime
    reply: Reply | None = None
    error: str | None = None


# ---- Push ----

class DeviceTokenIn(CamelModel):
    token: str = Field(min_length=20, max_length=200)
    platform: Literal["ios", "android"]


class DeviceTokenForget(CamelModel):
    token: str = Field(min_length=20, max_length=200)


# ---- Metric catalog (Overview; headlineMetrics must name these) ----
# id -> (default label, unit). See docs/mobile-api-plan.md, endpoint 5.
METRICS: dict[str, tuple[str, Unit]] = {
    "revenue": ("Revenue", "usd"),
    "grossMargin": ("Gross margin", "percent"),
    "netIncome": ("Net income", "usd"),
    "receivables": ("Owed to you", "usd"),
    "payables": ("You owe", "usd"),
    "runwayDays": ("Runway", "days"),
    "breakeven": ("Breakeven revenue", "usd"),
}
