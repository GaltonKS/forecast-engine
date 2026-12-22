"""Mobile API stubs (Task 0.1): every endpoint answers in the app's exact shape.

The expected keys below are copied from src/types/index.ts in
GaltonKS/mobileApp. (required keys, optional keys) per type. If the app's
types change, change these and app/mobile_schema.py together.
"""
import re
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.mobile_schema import Forecast, iso  # noqa: E402

ADMIN = "admin-key"

TYPES = {
    "Session": ({"token", "user", "tenantId", "expiresAt"}, set()),
    "User": ({"id", "firstName", "email"}, set()),
    "TenantConfig": ({"id", "name", "accentColor", "vocabulary", "headlineMetrics", "panels",
                      "starterQuestions", "features"}, set()),
    "Overview": ({"asOf", "cash", "metrics", "nextSteps"}, set()),
    "CashSummary": ({"today", "range", "horizonLabel"}, set()),
    "Range": ({"p10", "p50", "p90", "unit"}, set()),
    "Metric": ({"id", "label", "value", "unit"}, {"change", "range"}),
    "MetricChange": ({"value", "unit", "direction", "good", "period"}, set()),
    "NextStep": ({"id", "title", "detail", "action"}, set()),
    "Forecast": ({"horizon", "asOf", "unit", "today", "mostLikely", "safetyLine", "points", "stats",
                  "method"}, set()),
    "ForecastPoint": ({"date", "p10", "p50", "p90"}, set()),
    "StatTile": ({"label", "value", "unit"}, {"detail"}),
    "QueryJob": ({"id", "status", "question", "createdAt"}, {"result", "error"}),
    "QueryResult": ({"answer", "range", "rangeLabel", "assumptions"}, set()),
    "SavedIdea": ({"id", "title", "question", "createdAt", "result"}, set()),
    "Connection": ({"id", "system", "name", "status", "lastSync"}, {"message"}),
}
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def shape(obj, type_name):
    required, optional = TYPES[type_name]
    keys = set(obj)
    assert required <= keys, f"{type_name} is missing {required - keys}"
    assert keys <= required | optional, f"{type_name} has extra {keys - required - optional}"


def h(key=ADMIN):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/mobile.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        t = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        yield c, t, url


def key(c, kind, tenant_id=None):
    r = c.post("/admin/keys", json={"name": "t", "kind": kind, "tenant_id": tenant_id}, headers=h())
    return r.json()["key"]


def test_new_tables_exist(env):
    _, _, url = env
    names = set(inspect(create_engine(url)).get_table_names())
    assert {"users", "sessions", "tenant_profiles", "baseline_forecasts", "saved_ideas", "usage_events"} <= names


def test_sign_in_and_out(env):
    c, _, _ = env
    r = c.post("/auth/sign-in", json={"email": " Sam@Acme.test ", "password": "pw"})
    assert r.status_code == 200 and r.headers["x-stub"] == "true"
    s = r.json()
    shape(s, "Session")
    shape(s["user"], "User")
    assert s["user"]["email"] == "sam@acme.test"
    assert ISO_UTC.match(s["expiresAt"])
    assert c.post("/auth/sign-out", headers=h()).status_code == 204


def test_config_defaults_use_the_company_name(env):
    c, t, _ = env
    cfg = c.get(f"/tenants/{t}/config", headers=h()).json()
    shape(cfg, "TenantConfig")
    assert cfg["id"] == t and cfg["name"] == "Acme Plumbing"
    assert cfg["accentColor"] is None  # null, not left out
    assert cfg["headlineMetrics"] == ["revenue", "grossMargin", "receivables", "payables"]
    assert len(cfg["starterQuestions"]) == 3


def test_config_put_validates_metrics_and_needs_staff(env):
    c, t, _ = env
    body = {"accentColor": "#1A6B5C", "headlineMetrics": ["revenue", "runwayDays"],
            "panels": ["cash", "metrics"], "starterQuestions": ["Can we hire?"], "cashSafetyLine": 40000}
    r = c.put(f"/tenants/{t}/config", json=body, headers=h())
    assert r.status_code == 200, r.text
    shape(r.json(), "TenantConfig")
    assert "cashSafetyLine" not in r.json()

    bad = c.put(f"/tenants/{t}/config", json={**body, "headlineMetrics": ["profitz"]}, headers=h())
    assert bad.status_code == 422 and "profitz" in bad.json()["detail"]

    tenant_key = key(c, "tenant", t)
    assert c.put(f"/tenants/{t}/config", json=body, headers=h(tenant_key)).status_code == 403
    assert c.put(f"/tenants/{t}/config", json=body, headers=h(key(c, "service"))).status_code == 200


def test_overview(env):
    c, t, _ = env
    o = c.get(f"/tenants/{t}/overview", headers=h()).json()
    shape(o, "Overview")
    shape(o["cash"], "CashSummary")
    shape(o["cash"]["range"], "Range")
    assert o["cash"]["horizonLabel"] == "in 3 months"
    for m in o["metrics"]:
        shape(m, "Metric")
        if "change" in m:
            shape(m["change"], "MetricChange")
    assert len(o["nextSteps"]) == 2
    for s in o["nextSteps"]:
        shape(s, "NextStep")
        assert s["action"]["type"] in ("ask", "saved", "forecast")


@pytest.mark.parametrize("horizon,months", [("3m", 3), ("6m", 6), ("12m", 12)])
def test_cash_forecast_horizons(env, horizon, months):
    c, t, _ = env
    f = c.get(f"/tenants/{t}/cash-forecast", params={"horizon": horizon}, headers=h()).json()
    shape(f, "Forecast")
    assert f["horizon"] == horizon and len(f["points"]) == months
    for p in f["points"]:
        shape(p, "ForecastPoint")
        assert ISO_UTC.match(p["date"])
    for s in f["stats"]:
        shape(s, "StatTile")
    assert 3 <= len(f["method"]) <= 5


def test_cash_forecast_rejects_weekly_horizons(env):
    c, t, _ = env
    assert c.get(f"/tenants/{t}/cash-forecast", params={"horizon": "13w"}, headers=h()).status_code == 422


def test_null_safety_line_is_sent_as_null():
    from app.routes import _samples

    out = Forecast.model_validate(_samples.forecast("3m", safety_line=None).model_dump()).model_dump(
        mode="json", by_alias=True)
    assert "safetyLine" in out and out["safetyLine"] is None
    assert "detail" not in out["stats"][1]  # optional and unset: left out


def test_questions(env):
    c, t, _ = env
    r = c.post(f"/tenants/{t}/questions", json={"question": "Can we hire two people?"}, headers=h())
    assert r.status_code == 202
    job = r.json()
    shape(job, "QueryJob")
    assert job["status"] == "queued" and "result" not in job and "error" not in job

    done = c.get(f"/tenants/{t}/questions/{job['id']}", headers=h()).json()
    shape(done, "QueryJob")
    shape(done["result"], "QueryResult")
    shape(done["result"]["range"], "Range")


def test_saved_ideas(env):
    c, t, _ = env
    ideas = c.get(f"/tenants/{t}/saved-ideas", headers=h()).json()
    assert isinstance(ideas, list)
    for i in ideas:
        shape(i, "SavedIdea")
        shape(i["result"], "QueryResult")
    one = c.get(f"/tenants/{t}/saved-ideas/{uuid.uuid4()}", headers=h()).json()
    shape(one, "SavedIdea")

    r = c.post(f"/tenants/{t}/saved-ideas", json={"jobId": str(uuid.uuid4()), "title": "Hiring"}, headers=h())
    assert r.status_code == 201
    shape(r.json(), "SavedIdea")
    # Numbers come from the job, never from the client.
    sneaky = {"jobId": str(uuid.uuid4()), "result": {"answer": "x"}}
    assert c.post(f"/tenants/{t}/saved-ideas", json=sneaky, headers=h()).status_code == 422


def test_connections(env):
    c, t, _ = env
    rows = c.get(f"/tenants/{t}/connections", headers=h()).json()
    for row in rows:
        shape(row, "Connection")
        assert "lastSync" in row


def test_usage_events(env):
    c, t, _ = env
    ok = {"name": "screen_viewed", "at": "2026-12-04T17:00:00Z", "props": {"screen": "overview"}}
    assert c.post(f"/tenants/{t}/usage-events", json=ok, headers=h()).status_code == 204
    assert c.post(f"/tenants/{t}/usage-events", json={**ok, "name": "hacked"}, headers=h()).status_code == 422
    many = {**ok, "props": {f"k{i}": i for i in range(11)}}
    assert c.post(f"/tenants/{t}/usage-events", json=many, headers=h()).status_code == 422
    long = {**ok, "props": {"screen": "x" * 101}}
    assert c.post(f"/tenants/{t}/usage-events", json=long, headers=h()).status_code == 422


def test_create_user_needs_staff(env):
    c, t, _ = env
    body = {"email": "Sam@Acme.test", "firstName": "Sam", "password": "correct horse battery"}
    r = c.post(f"/tenants/{t}/users", json=body, headers=h())
    assert r.status_code == 201
    shape(r.json(), "User")
    assert "password" not in r.text
    assert c.post(f"/tenants/{t}/users", json=body, headers=h(key(c, "tenant", t))).status_code == 403
    assert c.post(f"/tenants/{t}/users", json={**body, "password": "short"}, headers=h()).status_code == 422


TENANT_ROUTES = [
    ("get", "/config", None),
    ("get", "/overview", None),
    ("get", "/cash-forecast", None),
    ("post", "/questions", {"question": "hi"}),
    ("get", f"/questions/{uuid.uuid4()}", None),
    ("get", "/saved-ideas", None),
    ("get", f"/saved-ideas/{uuid.uuid4()}", None),
    ("post", "/saved-ideas", {"jobId": str(uuid.uuid4())}),
    ("get", "/connections", None),
    ("post", "/usage-events", {"name": "app_opened", "at": "2026-12-04T17:00:00Z"}),
]


@pytest.mark.parametrize("method,path,body", TENANT_ROUTES)
def test_stubs_keep_tenant_isolation(env, method, path, body):
    c, acme, _ = env
    bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
    acme_key = key(c, "tenant", acme)
    kw = {"json": body} if body is not None else {}
    assert getattr(c, method)(f"/tenants/{bravo}{path}", headers=h(acme_key), **kw).status_code == 404
    assert getattr(c, method)(f"/tenants/{uuid.uuid4()}{path}", headers=h(), **kw).status_code == 404
    assert getattr(c, method)(f"/tenants/{acme}{path}", **kw).status_code == 401
    assert getattr(c, method)(f"/tenants/{acme}{path}", headers=h(acme_key), **kw).status_code in (200, 201, 202, 204)


def test_iso_is_utc_with_z():
    from datetime import datetime, timedelta, timezone

    assert iso(datetime(2026, 12, 4, 12, 0, tzinfo=timezone(timedelta(hours=-5)))) == "2026-12-04T17:00:00Z"
    assert iso(datetime(2026, 12, 4, 17, 0, 0, 123456)) == "2026-12-04T17:00:00Z"


def test_existing_routes_unchanged_and_snake_case(env):
    c, t, _ = env
    r = c.get(f"/tenants/{t}", headers=h()).json()
    assert set(r) == {"id", "name", "created_at"}
    paths = set(c.get("/openapi.json").json()["paths"])
    for p in ["/admin/keys", "/tenants", "/tenants/{tenant_id}/actuals/upload", "/tenants/{tenant_id}/forecasts",
              "/tenants/{tenant_id}/forecast-jobs", "/tenants/{tenant_id}/query", "/tenants/{tenant_id}/jobs/{job_id}"]:
        assert p in paths
