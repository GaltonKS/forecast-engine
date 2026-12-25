"""Questions in the app's shape (Task 1.4)."""
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from llm.answer import money  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
HIRE = "What if we hire two engineers in March at $120k a year each?"
BASELINE = "What will revenue look like next year?"
POEM = "Write me a poem about our finances"


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/questions.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        yield c, acme, bravo, url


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


def upload_ready(c, tenant):
    for path in (SAMPLE, BALANCES):
        r = c.post(f"/tenants/{tenant}/actuals/upload",
                   files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
        assert r.status_code == 200, r.text


def ask(c, tenant, question, token=ADMIN):
    r = c.post(f"/tenants/{tenant}/questions", json={"question": question}, headers=h(token))
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["status"] == "queued" and job["question"] == question
    assert "result" not in job and "error" not in job
    return c.get(f"/tenants/{tenant}/questions/{job['id']}", headers=h(token)).json()


def raw_job(c, tenant, job_id):
    return c.get(f"/tenants/{tenant}/jobs/{job_id}", headers=h()).json()


def test_questions_need_the_model(env):
    c, acme, _, _ = env
    upload_ready(c, acme)
    r = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h())
    assert r.status_code == 503
    assert "LLM_BASE_URL" not in r.text


def test_scenario_answer_uses_engine_cash_numbers(env, fake_llm):
    c, acme, _, _ = env
    upload_ready(c, acme)
    done = ask(c, acme, HIRE)
    assert done["status"] == "done", done
    assert "x-stub" not in done
    result = done["result"]
    raw = raw_job(c, acme, done["id"])["result"]
    scenario = raw["comparison"]["scenarios"][0]["forecast"]
    baseline = raw["comparison"]["baseline"]
    band = scenario["uncertainty"]["months"][-1]["cash"]
    base_band = baseline["uncertainty"]["months"][-1]["cash"]
    assert result["range"] == {"p10": band["p10"], "p50": band["p50"], "p90": band["p90"], "unit": "usd"}
    assert result["rangeLabel"].startswith("Cash at the end of ")
    assert money(band["p50"]) in result["answer"]
    assert money(band["p10"]) in result["answer"]
    assert money(band["p90"]) in result["answer"]
    delta = band["p50"] - base_band["p50"]
    assert money(abs(delta)) in result["answer"]
    assert "Salary cost only" in result["assumptions"]
    explanation = raw["interpretation"]["explanation"]
    assert explanation not in result["answer"]


def test_baseline_answer_uses_baseline_cash(env, fake_llm):
    c, acme, _, _ = env
    upload_ready(c, acme)
    done = ask(c, acme, BASELINE)
    assert done["status"] == "done", done
    raw = raw_job(c, acme, done["id"])["result"]
    assert raw["interpretation"]["intent"] == "baseline"
    band = raw["comparison"]["baseline"]["uncertainty"]["months"][-1]["cash"]
    assert done["result"]["range"]["p50"] == band["p50"]
    assert money(band["p50"]) in done["result"]["answer"]
    assert "without the change" not in done["result"]["answer"]


def test_unsupported_question_fails_in_plain_language(env, fake_llm):
    c, acme, _, _ = env
    upload_ready(c, acme)
    done = ask(c, acme, POEM)
    assert done["status"] == "failed"
    assert "result" not in done
    assert done["error"]
    assert "poem" in done["error"].lower()
    assert "unsupported_reason" not in done["error"]
    raw = raw_job(c, acme, done["id"])
    assert raw["status"] == "done"  # the query job itself still stores the interpretation


def test_model_down_hides_internal_error(env, fake_llm):
    import httpx

    c, acme, _, _ = env
    upload_ready(c, acme)
    fake_llm(transport=httpx.MockTransport(lambda req: httpx.Response(503, text="cold start")))
    done = ask(c, acme, HIRE)
    assert done["status"] == "failed"
    assert done["error"] == "The assistant is temporarily unavailable. Try again shortly."
    raw = raw_job(c, acme, done["id"])
    assert "503" in (raw["error"] or "")
    assert "503" not in done["error"]
    assert "cold start" not in done["error"]


def test_daily_cap(tmp_path, fake_llm):
    url = f"sqlite:///{tmp_path}/cap.db"
    settings = Settings(database_url=url, api_key=ADMIN, cors_origins=[], question_daily_limit=2)
    with TestClient(create_app(settings)) as c:
        acme = c.post("/tenants", json={"name": "Acme"}, headers=h()).json()["id"]
        upload_ready(c, acme)
        assert c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h()).status_code == 202
        assert c.post(f"/tenants/{acme}/questions", json={"question": BASELINE}, headers=h()).status_code == 202
        third = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h())
        assert third.status_code == 429
        assert "limit" in third.json()["detail"].lower()


def test_user_can_ask_and_cannot_read_another_tenant(env, fake_llm):
    c, acme, bravo, _ = env
    upload_ready(c, acme)
    upload_ready(c, bravo)
    created = c.post(f"/tenants/{acme}/users",
                     json={"email": "dana@acme.test", "firstName": "Dana", "password": PW}, headers=h())
    assert created.status_code == 201, created.text
    token = c.post("/auth/sign-in", json={"email": "dana@acme.test", "password": PW}).json()["token"]
    done = ask(c, acme, HIRE, token=token)
    assert done["status"] == "done"
    assert c.get(f"/tenants/{bravo}/questions/{done['id']}", headers=h(token)).status_code == 404
    other = ask(c, bravo, HIRE)
    assert c.get(f"/tenants/{acme}/questions/{other['id']}", headers=h(token)).status_code == 404
    assert c.get(f"/tenants/{acme}/questions/{uuid.uuid4()}", headers=h(token)).status_code == 404
    assert c.post(f"/tenants/{acme}/query", json={"prompt": HIRE}, headers=h(token)).status_code == 403
