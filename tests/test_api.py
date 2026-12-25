import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings, _normalize_db_url  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import Base  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402

SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
KEY = "test-key"
H = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def client(tmp_path):
    # TEST_DATABASE_URL=postgresql://... runs these against Postgres; tables are
    # dropped first so every test starts clean. Default: a fresh SQLite file.
    url = os.getenv("TEST_DATABASE_URL")
    if url:
        url = _normalize_db_url(url)
        engine = create_engine(url)
        Base.metadata.drop_all(engine)
        engine.dispose()
    else:
        url = f"sqlite:///{tmp_path}/test.db"
    settings = Settings(database_url=url, api_key=KEY, cors_origins=[])
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def tenant(client):
    return client.post("/tenants", json={"name": "Acme"}, headers=H).json()["id"]


def upload(client, tenant, content: bytes, name="data.csv"):
    return client.post(
        f"/tenants/{tenant}/actuals/upload",
        files={"file": (name, content, "text/csv")},
        headers=H,
    )


def test_health_is_public(client):
    assert client.get("/health").json()["status"] == "ok"


def test_api_key_required(client):
    assert client.post("/tenants", json={"name": "x"}).status_code == 401
    assert client.post("/tenants", json={"name": "x"}, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.post("/tenants", json={"name": "x"}, headers={"X-API-Key": KEY}).status_code == 201


def test_full_flow(client, tenant):
    r = upload(client, tenant, SAMPLE.read_bytes())
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["months_in_history"] == 24 and s["accounts"] == 8 and s["gaps"] == []

    hist = client.get(f"/tenants/{tenant}/actuals/monthly", headers=H).json()
    assert len(hist) == 24

    r = client.post(
        f"/tenants/{tenant}/forecasts",
        json={"horizon_months": 6, "overrides": {"revenue_growth": 0.02}},
        headers=H,
    )
    assert r.status_code == 201, r.text
    f = r.json()
    assert len(f["months"]) == 6
    assert f["drivers"]["revenue_growth"]["overridden"] is True
    assert "revenue" in f["formulas"]

    listed = client.get(f"/tenants/{tenant}/forecasts", headers=H).json()
    assert listed[0]["id"] == f["id"] and listed[0]["overrides"] == {"revenue_growth": 0.02}

    again = client.get(f"/tenants/{tenant}/forecasts/{f['id']}", headers=H).json()
    assert again["months"] == f["months"]


def test_reupload_replaces_not_duplicates(client, tenant):
    upload(client, tenant, b"period,account,category,amount\n2024-01-01,Sales,revenue,100\n")
    upload(client, tenant, b"period,account,category,amount\n2024-01-01,Sales,revenue,250\n")
    hist = client.get(f"/tenants/{tenant}/actuals/monthly", headers=H).json()
    assert hist == [
        {"period": "2024-01-01", "revenue": 250.0, "cogs": 0.0, "opex": 0.0, "other": 0.0,
         "interest": 0.0, "tax": 0.0, "gross_profit": 250.0, "net_income": 250.0}
    ]


def test_bad_uploads(client, tenant):
    assert upload(client, tenant, b"nonsense\x00\xff").status_code == 422
    r = upload(client, tenant, b"period,account,category,amount\n2024-01-01,Sales,sales,1\n")
    assert r.status_code == 422 and "row 2" in r.json()["detail"]
    upload(client, tenant, b"period,account,category,amount\n2024-01-01,Sales,revenue,1\n")
    r = upload(client, tenant, b"period,account,category,amount\n2024-02-01,Sales,opex,1\n")
    assert r.status_code == 422 and "already stored" in r.json()["detail"]


def test_forecast_errors(client, tenant):
    r = client.post(f"/tenants/{tenant}/forecasts", json={}, headers=H)
    assert r.status_code == 422 and "No financial data" in r.json()["detail"]
    upload(client, tenant, b"period,account,category,amount\n2024-01-01,Sales,revenue,1\n")
    r = client.post(f"/tenants/{tenant}/forecasts", json={}, headers=H)
    assert r.status_code == 422 and "at least 3 months" in r.json()["detail"]


def test_tenant_isolation(client, tenant):
    upload(client, tenant, SAMPLE.read_bytes())
    fid = client.post(f"/tenants/{tenant}/forecasts", json={}, headers=H).json()["id"]
    other = client.post("/tenants", json={"name": "Other"}, headers=H).json()["id"]
    assert client.get(f"/tenants/{other}/forecasts/{fid}", headers=H).status_code == 404
    assert client.get(f"/tenants/{other}/actuals/monthly", headers=H).status_code == 422
    assert client.get("/tenants/00000000-0000-0000-0000-000000000000", headers=H).status_code == 404


def test_render_db_url_normalized():
    assert _normalize_db_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert _normalize_db_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"


# ---------- step 4: background jobs (in-process fallback, no broker) ----------

def test_forecast_job_runs_and_saves_forecast(client, tenant):
    upload(client, tenant, SAMPLE.read_bytes())
    r = client.post(f"/tenants/{tenant}/forecast-jobs", json={"horizon_months": 6}, headers=H)
    assert r.status_code == 202 and r.json()["status"] == "queued"
    job = client.get(f"/tenants/{tenant}/jobs/{r.json()['id']}", headers=H).json()
    assert job["status"] == "done", job
    assert job["result"]["uncertainty"]["simulations"] == 1000
    saved = client.get(f"/tenants/{tenant}/forecasts/{job['forecast_id']}", headers=H)
    assert saved.status_code == 200
    assert saved.json()["months"] == job["result"]["months"]


def test_scenario_job(client, tenant):
    upload(client, tenant, SAMPLE.read_bytes())
    body = {"scenarios": [{"name": "Hire", "adjustments": [
        {"line": "opex", "kind": "add", "value": 30000, "start": "2026-03-01"}]}]}
    r = client.post(f"/tenants/{tenant}/scenario-jobs", json=body, headers=H)
    job = client.get(f"/tenants/{tenant}/jobs/{r.json()['id']}", headers=H).json()
    assert job["status"] == "done", job
    assert job["result"]["scenarios"][0]["delta_point"]["net_income"] == -300000
    jobs = client.get(f"/tenants/{tenant}/jobs?kind=scenarios", headers=H).json()
    assert [j["id"] for j in jobs] == [job["id"]] and "result" not in jobs[0]


def test_job_without_data_is_rejected_up_front(client, tenant):
    r = client.post(f"/tenants/{tenant}/forecast-jobs", json={}, headers=H)
    assert r.status_code == 422


def test_failed_job_reports_error(client, tenant):
    # 8 months of data, ETS needs 12: the job fails with a readable reason
    rows = "period,account,category,amount\n" + "".join(
        f"2025-{m:02d}-01,Sales,revenue,100\n" for m in range(1, 9))
    upload(client, tenant, rows.encode())
    r = client.post(f"/tenants/{tenant}/forecast-jobs", json={"method": "ets"}, headers=H)
    job = client.get(f"/tenants/{tenant}/jobs/{r.json()['id']}", headers=H).json()
    assert job["status"] == "failed" and "needs 12 months" in job["error"]


def test_jobs_are_tenant_scoped(client, tenant):
    upload(client, tenant, SAMPLE.read_bytes())
    job_id = client.post(f"/tenants/{tenant}/forecast-jobs", json={}, headers=H).json()["id"]
    other = client.post("/tenants", json={"name": "Other"}, headers=H).json()["id"]
    assert client.get(f"/tenants/{other}/jobs/{job_id}", headers=H).status_code == 404
    assert client.get(f"/tenants/{other}/jobs", headers=H).json() == []


def test_queue_down_returns_503_and_marks_job_failed(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/q.db", api_key=KEY, cors_origins=[],
                        broker_url="redis://127.0.0.1:1/0")  # nothing listens on port 1
    with TestClient(create_app(settings)) as c:
        t = c.post("/tenants", json={"name": "Q"}, headers=H).json()["id"]
        upload(c, t, SAMPLE.read_bytes())
        r = c.post(f"/tenants/{t}/forecast-jobs", json={}, headers=H)
        assert r.status_code == 503
        jobs = c.get(f"/tenants/{t}/jobs", headers=H).json()
        assert jobs[0]["status"] == "failed" and "job queue" in jobs[0]["error"]


# ---------- stuck jobs time out ----------

@pytest.fixture
def idle_queue(tmp_path):
    """An app whose queue accepts jobs but has no worker (in-memory broker)."""
    from sqlalchemy.orm import sessionmaker

    url = f"sqlite:///{tmp_path}/idle.db"

    def make(timeout_minutes):
        s = Settings(database_url=url, api_key=KEY, cors_origins=[], broker_url="memory://",
                     job_timeout_minutes=timeout_minutes)
        return TestClient(create_app(s))

    return make, sessionmaker(bind=create_engine(url), expire_on_commit=False)


def _queued_job(c):
    t = c.post("/tenants", json={"name": "Idle"}, headers=H).json()["id"]
    upload(c, t, SAMPLE.read_bytes())
    r = c.post(f"/tenants/{t}/forecast-jobs", json={"simulations": 0}, headers=H)
    assert r.status_code == 202
    return t, r.json()["id"]


def test_job_nobody_picks_up_times_out(idle_queue):
    make, _ = idle_queue
    with make(10) as c:
        t, j = _queued_job(c)
        assert c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()["status"] == "queued"
    with make(0) as c:  # same database, timeout now passed
        job = c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()
        assert job["status"] == "failed" and "no worker picked" in job["error"]
        assert job["finished_at"]
        assert c.get(f"/tenants/{t}/jobs?status=failed", headers=H).json()[0]["id"] == j


def test_job_stuck_running_times_out(idle_queue):
    import uuid as _uuid
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import update as sa_update

    from app.models import Job

    make, Sessions = idle_queue
    with make(10) as c:
        t, j = _queued_job(c)
        with Sessions() as db:  # a worker started it 11 minutes ago and died
            db.execute(sa_update(Job).where(Job.id == _uuid.UUID(j)).values(
                status="running", started_at=datetime.now(timezone.utc) - timedelta(minutes=11)))
            db.commit()
        job = c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()
        assert job["status"] == "failed" and "didn't finish" in job["error"]


def test_timed_out_job_is_not_run_later(idle_queue):
    import uuid as _uuid

    from app.jobs import execute_job

    make, Sessions = idle_queue
    with make(0) as c:
        t, j = _queued_job(c)
        assert c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()["status"] == "failed"
        execute_job(Sessions, _uuid.UUID(j))  # the worker finally gets the message
        job = c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()
        assert job["status"] == "failed" and job["result"] is None
        assert c.get(f"/tenants/{t}/forecasts", headers=H).json() == []


def test_result_arriving_after_timeout_is_dropped(idle_queue, monkeypatch):
    """Worker is mid-run when the API times the job out: the late result must
    not flip the job to done, and no orphan forecast row is saved."""
    import uuid as _uuid
    from datetime import timedelta

    import app.jobs as jobs_mod

    make, Sessions = idle_queue
    real = jobs_mod.run_forecast
    with make(10) as c:
        t, j = _queued_job(c)

        def slow_forecast(monthly, req):
            resp = real(monthly, req)
            with Sessions() as db:  # meanwhile, a poll finds the job overdue
                jobs_mod.expire_stale_jobs(db, _uuid.UUID(t), timedelta(minutes=-1))
            return resp

        monkeypatch.setattr(jobs_mod, "run_forecast", slow_forecast)
        jobs_mod.execute_job(Sessions, _uuid.UUID(j))
        job = c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()
        assert job["status"] == "failed" and job["result"] is None and job["forecast_id"] is None
        assert c.get(f"/tenants/{t}/forecasts", headers=H).json() == []


def test_finished_jobs_never_time_out(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/f.db", api_key=KEY, cors_origins=[],
                        job_timeout_minutes=0)  # everything unfinished is overdue at once
    with TestClient(create_app(settings)) as c:
        t = c.post("/tenants", json={"name": "F"}, headers=H).json()["id"]
        upload(c, t, SAMPLE.read_bytes())
        j = c.post(f"/tenants/{t}/forecast-jobs", json={"simulations": 0}, headers=H).json()["id"]
        job = c.get(f"/tenants/{t}/jobs/{j}", headers=H).json()
        assert job["status"] == "done" and job["error"] is None


# ---------- step 5: /query (stand-in model) ----------

@pytest.fixture
def fake_llm(monkeypatch):
    import app.jobs as jobs_mod
    from llm.client import LLMConfig
    from llm.evals import fake_transport

    def use(replies=None, transport=None):
        t = transport or fake_transport(replies)
        monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
            base_url="http://llm.test/v1", model="fake", transport=t, timeout_seconds=1))

    use()
    return use


def ask(c, t, prompt, **kw):
    r = c.post(f"/tenants/{t}/query", json={"prompt": prompt, **kw}, headers=H)
    assert r.status_code == 202, r.text
    return c.get(f"/tenants/{t}/jobs/{r.json()['id']}", headers=H).json()


def test_query_not_configured_is_503(client, tenant, monkeypatch):
    for k in ("LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    upload(client, tenant, SAMPLE.read_bytes())
    r = client.post(f"/tenants/{tenant}/query", json={"prompt": "hi"}, headers=H)
    assert r.status_code == 503 and "LLM_BASE_URL" in r.json()["detail"]


def test_query_runs_scenarios_and_saves_them_with_the_prompt(client, tenant, fake_llm):
    upload(client, tenant, SAMPLE.read_bytes())
    prompt = "Compare hiring 2 vs 4 engineers in March, each costing 10k a month"
    job = ask(client, tenant, prompt)
    assert job["kind"] == "query" and job["status"] == "done", job
    res = job["result"]
    assert res["interpretation"]["intent"] == "scenarios"
    assert [s["name"] for s in res["comparison"]["scenarios"]] == ["Hire 2", "Hire 4"]
    deltas = [s["delta_point"]["net_income"] for s in res["comparison"]["scenarios"]]
    assert deltas == [-200000, -400000]  # 10 months (Mar-Dec) x 20k / 40k: the engine's math
    assert res["summary"][0].startswith("Baseline, next 12 months")
    assert res["summary"][2] == "Hire 4: net income -400k vs baseline; revenue unchanged."
    assert res["llm"]["model"] == "fake" and res["llm"]["attempts"] == 1
    saved = client.get(f"/tenants/{tenant}/forecasts", headers=H).json()
    prompted = [f for f in saved if f["prompt"] == prompt]
    assert {f["id"] for f in prompted} == set(res["forecast_ids"])
    assert all(f["prompt"] in (None, prompt) for f in saved)


def test_query_baseline_and_horizon(client, tenant, fake_llm):
    upload(client, tenant, SAMPLE.read_bytes())
    res = ask(client, tenant, "Show me the forecast for the next two years", simulations=0)["result"]
    assert res["interpretation"]["intent"] == "baseline"
    assert len(res["comparison"]["baseline"]["months"]) == 24 and res["comparison"]["scenarios"] == []
    assert res["forecast_ids"] == []


def test_query_unsupported_and_interpret_only(client, tenant, fake_llm):
    upload(client, tenant, SAMPLE.read_bytes())
    res = ask(client, tenant, "Write me a poem about our finances")["result"]
    assert res["interpretation"]["intent"] == "unsupported" and res["comparison"] is None
    assert "poem" in res["interpretation"]["unsupported_reason"]
    res = ask(client, tenant, "Raise prices 5% starting in April", run=False)["result"]
    assert res["interpretation"]["scenarios"][0]["adjustments"][0]["value"] == 0.05
    assert res["comparison"] is None and res["forecast_ids"] == []


def test_query_fails_cleanly_when_model_is_down(client, tenant, fake_llm):
    import httpx

    fake_llm(transport=httpx.MockTransport(lambda req: httpx.Response(503, text="cold start")))
    upload(client, tenant, SAMPLE.read_bytes())
    job = ask(client, tenant, "Raise prices 5% starting in April")
    assert job["status"] == "failed" and job["error"].startswith("Model endpoint returned 503; still unavailable")
    saved = client.get(f"/tenants/{tenant}/forecasts", headers=H).json()
    assert all(f["prompt"] is None for f in saved)  # upload may store a baseline; the failed query must not


def test_query_warnings_reach_the_caller(client, tenant, fake_llm):
    upload(client, tenant, SAMPLE.read_bytes())
    res = ask(client, tenant, "What if revenue grows 30% a month?", simulations=0)["result"]
    assert any("unusually high" in w for w in res["warnings"])


def test_query_prompt_limits(client, tenant, fake_llm):
    assert client.post(f"/tenants/{tenant}/query", json={"prompt": ""}, headers=H).status_code == 422
    assert client.post(f"/tenants/{tenant}/query", json={"prompt": "x" * 2001}, headers=H).status_code == 422


# ---------- balance sheet, cash flow, runway ----------

def test_balances_upload_in_either_order(client, tenant):
    r = upload(client, tenant, BALANCES.read_bytes()).json()
    assert r["months_in_history"] == 0 and r["balance_months"] == 24 and not r["balance_sheet_ready"]
    assert "Upload the income statement" in r["note"]
    r = upload(client, tenant, SAMPLE.read_bytes()).json()
    assert r["balance_sheet_ready"] and r["balances_end"] == "2025-12-01" and r["note"] is None
    rows = client.get(f"/tenants/{tenant}/actuals/balances", headers=H).json()
    assert len(rows) == 24 and rows[-1]["cash"] == 720708.19
    assert rows[-1]["total_assets"] == pytest.approx(rows[-1]["total_liabilities"] + rows[-1]["equity"], abs=0.02)
    # balance rows don't leak into the income statement history
    monthly = client.get(f"/tenants/{tenant}/actuals/monthly", headers=H).json()
    assert len(monthly) == 24 and "cash" not in monthly[0]


def test_income_statement_only_upload_says_what_to_add(client, tenant):
    r = upload(client, tenant, SAMPLE.read_bytes()).json()
    assert not r["balance_sheet_ready"] and "Add month-end balances for 2025-12" in r["note"]


def test_forecast_includes_three_statements(client, tenant):
    upload(client, tenant, SAMPLE.read_bytes())
    upload(client, tenant, BALANCES.read_bytes())
    f = client.post(f"/tenants/{tenant}/forecasts", json={"horizon_months": 6, "simulations": 200}, headers=H).json()
    assert f["opening_balance"]["cash"] == 720708.19
    assert len(f["balance_sheet"]) == len(f["cash_flow"]) == 6
    assert all(abs(row["check"]) < 0.02 for row in f["balance_sheet"])
    assert f["cash"]["runway_months"] is None and "stays positive" in f["cash"]["note"]
    assert f["uncertainty"]["months"][0]["cash"]["p50"] > 0
    assert f["drivers"]["dso_days"]["value"] == pytest.approx(30, abs=2)
    saved = client.get(f"/tenants/{tenant}/forecasts/{f['id']}", headers=H).json()
    assert saved["balance_sheet"] == f["balance_sheet"]


def test_scenario_job_with_equity_raise(client, tenant):
    upload(client, tenant, SAMPLE.read_bytes())
    upload(client, tenant, BALANCES.read_bytes())
    body = {"simulations": 100, "scenarios": [{"name": "Raise", "adjustments": [
        {"line": "equity", "kind": "add", "value": 500000, "start": "2026-06-01", "end": "2026-06-01"}]}]}
    job_id = client.post(f"/tenants/{tenant}/scenario-jobs", json=body, headers=H).json()["id"]
    sc = client.get(f"/tenants/{tenant}/jobs/{job_id}", headers=H).json()["result"]["scenarios"][0]
    assert sc["delta_point"]["ending_cash"] == 500000 and sc["delta_point"]["net_income"] == 0
    assert sc["delta"]["ending_cash"]["p50"] == pytest.approx(500000, abs=1)


def test_query_runway_and_funding_with_balance_sheet(client, tenant, fake_llm):
    upload(client, tenant, SAMPLE.read_bytes())
    upload(client, tenant, BALANCES.read_bytes())
    res = ask(client, tenant, "How many months of cash runway do we have?")["result"]
    assert res["interpretation"]["intent"] == "baseline"
    assert any("Baseline: cash goes from 721k to" in line for line in res["summary"])
    res = ask(client, tenant, "What if we raise 500k from investors in June?", simulations=100)["result"]
    assert res["comparison"]["scenarios"][0]["delta_point"]["ending_cash"] == 500000
    assert "Raise 500k: ending cash +500k vs baseline." in res["summary"]


def test_query_cash_items_without_balance_sheet_warn(client, tenant, fake_llm):
    upload(client, tenant, SAMPLE.read_bytes())
    res = ask(client, tenant, "What if we raise 500k from investors in June?", simulations=0)["result"]
    assert any("no balance sheet" in w for w in res["warnings"])


def test_query_sends_the_companys_account_names_to_the_model(client, tenant, fake_llm):
    import json as _json

    import httpx

    from llm.evals import load_cases

    seen = []
    ideal = {c["prompt"]: c["ideal"] for c in load_cases()}

    def handler(request):
        body = _json.loads(request.content)
        seen.append(body["messages"][0]["content"])
        prompt = body["messages"][-1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": _json.dumps(ideal[prompt])}, "finish_reason": "stop"}]})

    fake_llm(transport=httpx.MockTransport(handler))
    upload(client, tenant, SAMPLE.read_bytes())
    upload(client, tenant, BALANCES.read_bytes())
    assert ask(client, tenant, "Hosting costs go up 10% from February", simulations=0)["status"] == "done"
    assert "cogs: Hosting, Payment processing" in seen[0]
    assert "Cash and runway questions: SUPPORTED" in seen[0]
