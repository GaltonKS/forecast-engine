"""Push notifications: device tokens, question finished, cash below the safety line."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import DeviceToken, JobNotify  # noqa: E402
from app.push import CASH_BODY, FAILED_BODY, READY_BODY  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
HIRE = "What if we hire two engineers in March at $120k a year each?"
TOKEN = "ExponentPushToken[test-device-aaa]"
FIGURE = "79154.4"


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/push.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme"}, headers=h()).json()["id"]
        yield c, acme, url


@pytest.fixture
def fake_llm(monkeypatch):
    import app.jobs as jobs_mod
    from llm.client import LLMConfig
    from llm.evals import fake_transport

    monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
        base_url="http://llm.test/v1", model="fake", transport=fake_transport(), timeout_seconds=1))


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr("app.push.send_expo", lambda messages: out.extend(messages))
    return out


def db(url):
    return Session(create_engine(url))


def add_user(c, tenant, email="sam@acme.test"):
    r = c.post(f"/tenants/{tenant}/users",
               json={"email": email, "firstName": "Sam", "password": PW}, headers=h())
    assert r.status_code == 201, r.text


def sign_in(c, email="sam@acme.test"):
    r = c.post("/auth/sign-in", json={"email": email, "password": PW})
    assert r.status_code == 200, r.text
    return r.json()["token"]


def upload_ready(c, tenant):
    for path in (SAMPLE, BALANCES):
        r = c.post(f"/tenants/{tenant}/actuals/upload",
                   files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
        assert r.status_code == 200, r.text


def test_register_and_forget_need_a_user_session(env):
    c, acme, url = env
    add_user(c, acme)
    token = sign_in(c)
    body = {"token": TOKEN, "platform": "ios"}
    assert c.post(f"/tenants/{acme}/device-tokens", json=body, headers=h()).status_code == 403
    assert c.post(f"/tenants/{acme}/device-tokens", json=body).status_code == 401
    bad = {"token": "not-a-token-value-here", "platform": "ios"}
    assert c.post(f"/tenants/{acme}/device-tokens", json=bad, headers=h(token)).status_code == 422
    assert c.post(f"/tenants/{acme}/device-tokens", json=body, headers=h(token)).status_code == 204
    with db(url) as s:
        row = s.scalars(select(DeviceToken)).one()
        assert row.token == TOKEN and row.platform == "ios"
    assert c.post(f"/tenants/{acme}/device-tokens/forget", json={"token": TOKEN},
                  headers=h(token)).status_code == 204
    with db(url) as s:
        assert s.scalars(select(DeviceToken)).first() is None


def test_question_finished_notifies_without_prompt_or_figures(env, fake_llm, sent):
    c, acme, url = env
    upload_ready(c, acme)
    add_user(c, acme)
    token = sign_in(c)
    assert c.post(f"/tenants/{acme}/device-tokens",
                  json={"token": TOKEN, "platform": "android"}, headers=h(token)).status_code == 204
    asked = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h(token))
    assert asked.status_code == 202, asked.text
    job = c.get(f"/tenants/{acme}/questions/{asked.json()['id']}", headers=h(token)).json()
    assert job["status"] == "done", job
    assert len(sent) == 1
    msg = sent[0]
    assert msg["to"] == TOKEN
    assert msg["body"] == READY_BODY
    assert msg["data"] == {"type": "question", "jobId": job["id"]}
    blob = str(msg)
    assert HIRE not in blob and FIGURE not in blob and "120k" not in blob
    with db(url) as s:
        assert s.scalars(select(JobNotify)).first() is None


def test_failed_question_notifies(env, fake_llm, sent):
    import httpx

    c, acme, _ = env
    upload_ready(c, acme)
    add_user(c, acme)
    token = sign_in(c)
    c.post(f"/tenants/{acme}/device-tokens", json={"token": TOKEN, "platform": "ios"}, headers=h(token))
    import app.jobs as jobs_mod
    from llm.client import LLMConfig

    jobs_mod.llm_config = lambda: LLMConfig(
        base_url="http://llm.test/v1", model="fake",
        transport=httpx.MockTransport(lambda req: httpx.Response(503, text="down")),
        timeout_seconds=1)
    asked = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h(token))
    job = c.get(f"/tenants/{acme}/questions/{asked.json()['id']}", headers=h(token)).json()
    assert job["status"] == "failed", job
    assert sent and sent[-1]["body"] == FAILED_BODY
    assert HIRE not in str(sent[-1])


def test_cash_below_safety_line_notifies_once(env, sent):
    c, acme, _ = env
    upload_ready(c, acme)
    add_user(c, acme)
    token = sign_in(c)
    c.post(f"/tenants/{acme}/device-tokens", json={"token": TOKEN, "platform": "ios"}, headers=h(token))
    cfg = {"headlineMetrics": ["revenue"], "panels": ["cash"], "starterQuestions": ["x"],
           "cashSafetyLine": 10_000_000}
    assert c.put(f"/tenants/{acme}/config", json=cfg, headers=h()).status_code == 200
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h()).status_code == 200
    cash = [m for m in sent if m["body"] == CASH_BODY]
    assert len(cash) == 1
    assert cash[0]["data"] == {"type": "cash"}
    assert FIGURE not in str(cash[0]) and "10000000" not in str(cash[0])
    sent.clear()
    assert c.post(f"/tenants/{acme}/baseline/refresh", headers=h()).status_code == 200
    assert [m for m in sent if m["body"] == CASH_BODY] == []
