"""Baseline forecast, Overview and cash forecast (Task 1.3)."""
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.baseline import PREPARING, SEED  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import BaselineForecast, Forecast, SavedIdea  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"

OVERVIEW_KEYS = {"asOf", "cash", "metrics", "nextSteps"}
FORECAST_KEYS = {"horizon", "asOf", "unit", "today", "mostLikely", "safetyLine", "points", "stats", "method"}


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/overview.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        yield c, acme, bravo, url


def db(url):
    return Session(create_engine(url))


def upload(c, tenant, path):
    r = c.post(f"/tenants/{tenant}/actuals/upload",
               files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
    assert r.status_code == 200, r.text
    return r


def ready(c, tenant):
    upload(c, tenant, SAMPLE)
    upload(c, tenant, BALANCES)
    r = c.post(f"/tenants/{tenant}/baseline/refresh", headers=h())
    assert r.status_code == 200, r.text
    return r.json()


def key(c, kind, tenant_id=None):
    r = c.post("/admin/keys", json={"name": "t", "kind": kind, "tenant_id": tenant_id}, headers=h())
    return r.json()["key"]


def test_overview_and_forecast_409_without_a_baseline(env):
    c, acme, _, _ = env
    for path in ("/overview", "/cash-forecast"):
        r = c.get(f"/tenants/{acme}{path}", headers=h())
        assert r.status_code == 409 and r.json()["detail"] == PREPARING


def test_refresh_needs_staff_and_data(env):
    c, acme, _, _ = env
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h()).status_code == 422
    upload(c, acme, SAMPLE)
    upload(c, acme, BALANCES)
    tenant_key = key(c, "tenant", acme)
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h(tenant_key)).status_code == 403
    created = c.post(f"/tenants/{acme}/users",
                     json={"email": "dana@acme.test", "firstName": "Dana", "password": PW}, headers=h())
    assert created.status_code == 201, created.text
    token = c.post("/auth/sign-in", json={"email": "dana@acme.test", "password": PW}).json()["token"]
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h(token)).status_code == 403
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h(key(c, "service"))).status_code == 200


def test_overview_metrics_and_next_steps(env):
    c, acme, _, url = env
    ready(c, acme)
    r = c.get(f"/tenants/{acme}/overview", headers=h())
    assert r.status_code == 200, r.text
    assert "x-stub" not in r.headers
    o = r.json()
    assert set(o) == OVERVIEW_KEYS
    assert o["cash"]["horizonLabel"] == "in 3 months"
    assert o["cash"]["today"] == pytest.approx(720708.19)
    assert set(o["cash"]["range"]) == {"p10", "p50", "p90", "unit"}
    ids = [m["id"] for m in o["metrics"]]
    assert ids[:5] == ["revenue", "grossMargin", "netIncome", "receivables", "payables"]
    assert "breakeven" in ids
    assert "runwayDays" not in ids  # sample cash stays positive through the horizon
    by_id = {m["id"]: m for m in o["metrics"]}
    assert by_id["revenue"]["value"] == pytest.approx(199981.78)
    assert by_id["revenue"]["change"]["good"] is True
    assert by_id["revenue"]["change"]["direction"] == "up"
    assert by_id["receivables"]["change"]["direction"] == "up"
    assert by_id["receivables"]["change"]["good"] is False  # receivables up is not good
    assert "change" not in by_id["payables"]
    assert "change" not in by_id["breakeven"]
    assert len(o["nextSteps"]) == 2
    assert o["nextSteps"][0]["action"] == {
        "type": "ask", "question": "What happens to cash if sales drop 10%?",
    }
    assert o["nextSteps"][1]["action"]["type"] == "forecast"

    with db(url) as s:
        row = s.get(BaselineForecast, uuid.UUID(acme))
        assert row is not None
        forecast = s.get(Forecast, row.forecast_id)
        assert forecast.horizon_months == 12
        assert forecast.result["uncertainty"]["seed"] == SEED
        assert forecast.result["uncertainty"]["simulations"] == 1000


def test_saved_idea_becomes_the_second_next_step(env):
    c, acme, _, url = env
    ready(c, acme)
    idea_id = uuid.uuid4()
    with db(url) as s:
        s.add(SavedIdea(
            id=idea_id, tenant_id=uuid.UUID(acme), job_id=uuid.uuid4(),
            title="Hire in March", question="Can we hire?",
            result={"answer": "x", "range": {"p10": 1, "p50": 2, "p90": 3, "unit": "usd"},
                    "rangeLabel": "Cash", "assumptions": []},
            created_at=datetime.now(timezone.utc),
        ))
        s.commit()
    steps = c.get(f"/tenants/{acme}/overview", headers=h()).json()["nextSteps"]
    assert steps[1]["action"] == {"type": "saved", "savedIdeaId": str(idea_id)}
    assert steps[1]["title"] == "Hire in March"


def test_cash_forecast_slices_one_baseline(env):
    c, acme, _, url = env
    ready(c, acme)
    seen = {}
    for horizon, months in (("3m", 3), ("6m", 6), ("12m", 12)):
        r = c.get(f"/tenants/{acme}/cash-forecast", params={"horizon": horizon}, headers=h())
        assert r.status_code == 200, r.text
        assert "x-stub" not in r.headers
        f = r.json()
        assert set(f) == FORECAST_KEYS
        assert f["horizon"] == horizon and f["unit"] == "usd"
        assert f["today"] == pytest.approx(720708.19)
        assert f["safetyLine"] is None
        assert len(f["points"]) == months
        assert f["mostLikely"] == f["points"][-1]["p50"]
        assert [s["label"] for s in f["stats"]] == ["Lowest likely cash", "Chance cash runs out"]
        assert f["stats"][1]["unit"] == "percent"
        assert 3 <= len(f["method"]) <= 5
        seen[horizon] = f["points"]
    assert seen["3m"] == seen["12m"][:3]
    assert seen["6m"] == seen["12m"][:6]
    with db(url) as s:
        before = len(list(s.scalars(select(Forecast).where(Forecast.tenant_id == uuid.UUID(acme)))))
    c.get(f"/tenants/{acme}/cash-forecast", params={"horizon": "6m"}, headers=h())
    with db(url) as s:
        after = len(list(s.scalars(select(Forecast).where(Forecast.tenant_id == uuid.UUID(acme)))))
        assert after == before  # reading slices the stored baseline; it does not run the engine


def test_safety_line_comes_from_the_profile(env):
    c, acme, _, _ = env
    ready(c, acme)
    body = {"accentColor": "#1A6B5C", "headlineMetrics": ["revenue"], "panels": ["cash"],
            "starterQuestions": ["Can we hire?"], "cashSafetyLine": 40000}
    assert c.put(f"/tenants/{acme}/config", json=body, headers=h()).status_code == 200
    f = c.get(f"/tenants/{acme}/cash-forecast", headers=h()).json()
    assert f["safetyLine"] == 40000
    overview = c.get(f"/tenants/{acme}/overview", headers=h()).json()
    assert "cashSafetyLine" not in overview


def test_same_data_and_seed_give_the_same_numbers(env):
    c, acme, _, _ = env
    ready(c, acme)
    first = c.get(f"/tenants/{acme}/cash-forecast", params={"horizon": "12m"}, headers=h()).json()
    overview = c.get(f"/tenants/{acme}/overview", headers=h()).json()
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h()).status_code == 200
    second = c.get(f"/tenants/{acme}/cash-forecast", params={"horizon": "12m"}, headers=h()).json()
    again = c.get(f"/tenants/{acme}/overview", headers=h()).json()
    assert second["points"] == first["points"]
    assert second["stats"] == first["stats"]
    assert again["cash"] == overview["cash"]
    assert again["metrics"] == overview["metrics"]


def test_failed_refresh_keeps_the_previous_baseline(env):
    c, acme, _, url = env
    ready(c, acme)
    with db(url) as s:
        before = s.get(BaselineForecast, uuid.UUID(acme)).forecast_id
    # Wipe income-statement rows so a refresh cannot run; the old baseline stays.
    with db(url) as s:
        from sqlalchemy import delete
        from app.models import Actual
        s.execute(delete(Actual))
        s.commit()
    r = c.post(f"/tenants/{acme}/baseline/refresh", headers=h())
    assert r.status_code == 422
    with db(url) as s:
        assert s.get(BaselineForecast, uuid.UUID(acme)).forecast_id == before


def test_user_can_read_own_overview_not_another_tenant(env):
    c, acme, bravo, _ = env
    ready(c, acme)
    ready(c, bravo)
    c.post(f"/tenants/{acme}/users",
           json={"email": "dana@acme.test", "firstName": "Dana", "password": PW}, headers=h())
    token = c.post("/auth/sign-in", json={"email": "dana@acme.test", "password": PW}).json()["token"]
    assert c.get(f"/tenants/{acme}/overview", headers=h(token)).status_code == 200
    assert c.get(f"/tenants/{bravo}/overview", headers=h(token)).status_code == 404
    assert c.get(f"/tenants/{bravo}/cash-forecast", headers=h(token)).status_code == 404
    acme_key = key(c, "tenant", acme)
    assert c.get(f"/tenants/{bravo}/overview", headers=h(acme_key)).status_code == 404


def test_weekly_horizon_is_rejected(env):
    c, acme, _, _ = env
    assert c.get(f"/tenants/{acme}/cash-forecast", params={"horizon": "13w"}, headers=h()).status_code == 422
