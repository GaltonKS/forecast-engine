"""Saved ideas, connections and usage log (Task 1.5)."""
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import SavedIdea, UsageEvent  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
HIRE = "What if we hire two engineers in March at $120k a year each?"
POEM = "Write me a poem about our finances"


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/saved.db"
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


def db(url):
    return Session(create_engine(url))


def upload_ready(c, tenant):
    for path in (SAMPLE, BALANCES):
        r = c.post(f"/tenants/{tenant}/actuals/upload",
                   files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
        assert r.status_code == 200, r.text


def sign_in(c, tenant, email="dana@acme.test"):
    created = c.post(f"/tenants/{tenant}/users",
                     json={"email": email, "firstName": "Dana", "password": PW}, headers=h())
    assert created.status_code == 201, created.text
    token = c.post("/auth/sign-in", json={"email": email, "password": PW}).json()["token"]
    return token, created.json()["id"]


def ask(c, tenant, question, token):
    r = c.post(f"/tenants/{tenant}/questions", json={"question": question}, headers=h(token))
    assert r.status_code == 202, r.text
    return c.get(f"/tenants/{tenant}/questions/{r.json()['id']}", headers=h(token)).json()


def test_save_copies_the_finished_job(env, fake_llm):
    c, acme, _, url = env
    upload_ready(c, acme)
    token, user_id = sign_in(c, acme)
    done = ask(c, acme, HIRE, token)
    assert done["status"] == "done", done

    sneaky = {"jobId": done["id"], "title": "Hiring", "result": {"answer": "client numbers"}}
    assert c.post(f"/tenants/{acme}/saved-ideas", json=sneaky, headers=h(token)).status_code == 422

    r = c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": done["id"]}, headers=h(token))
    assert r.status_code == 201, r.text
    assert "x-stub" not in r.headers
    idea = r.json()
    assert idea["title"] == HIRE
    assert idea["question"] == HIRE
    assert idea["result"] == done["result"]
    assert "client numbers" not in r.text

    listed = c.get(f"/tenants/{acme}/saved-ideas", headers=h(token)).json()
    assert [i["id"] for i in listed] == [idea["id"]]
    one = c.get(f"/tenants/{acme}/saved-ideas/{idea['id']}", headers=h(token)).json()
    assert one == idea

    with db(url) as s:
        row = s.get(SavedIdea, uuid.UUID(idea["id"]))
        assert str(row.user_id) == user_id
        assert str(row.job_id) == done["id"]
        assert row.result["answer"] == done["result"]["answer"]


def test_save_rejects_unfinished_failed_and_other_tenant_jobs(env, fake_llm):
    c, acme, bravo, url = env
    upload_ready(c, acme)
    upload_ready(c, bravo)
    token, _ = sign_in(c, acme)
    other, _ = sign_in(c, bravo, email="sam@bravo.test")

    queued = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h(token)).json()
    # TestClient finishes the background job before the next call, so insert a
    # queued row to prove a not-done job is 409.
    from app.models import Job
    pending_id = uuid.uuid4()
    with db(url) as s:
        s.add(Job(id=pending_id, tenant_id=uuid.UUID(acme), kind="query", status="queued",
                  request={"prompt": HIRE}))
        s.commit()
    pending = c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": str(pending_id)}, headers=h(token))
    assert pending.status_code == 409

    failed = ask(c, acme, POEM, token)
    assert failed["status"] == "failed"
    assert c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": failed["id"]},
                  headers=h(token)).status_code == 409

    theirs = ask(c, bravo, HIRE, other)
    assert c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": theirs["id"]},
                  headers=h(token)).status_code == 404
    assert c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": str(uuid.uuid4())},
                  headers=h(token)).status_code == 404
    assert c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": queued["id"]},
                  headers=h()).status_code == 403  # admin key is not a user session


def test_saved_ideas_are_shared_and_isolated(env, fake_llm):
    c, acme, bravo, _ = env
    upload_ready(c, acme)
    token, _ = sign_in(c, acme)
    other, _ = sign_in(c, acme, email="pat@acme.test")
    done = ask(c, acme, HIRE, token)
    idea = c.post(f"/tenants/{acme}/saved-ideas",
                  json={"jobId": done["id"], "title": "Two hires"}, headers=h(token)).json()
    assert idea["title"] == "Two hires"
    shared = c.get(f"/tenants/{acme}/saved-ideas", headers=h(other)).json()
    assert shared[0]["id"] == idea["id"]
    assert c.get(f"/tenants/{bravo}/saved-ideas/{idea['id']}", headers=h()).status_code == 404
    bravo_token, _ = sign_in(c, bravo, email="sam@bravo.test")
    assert c.get(f"/tenants/{bravo}/saved-ideas", headers=h(bravo_token)).json() == []
    assert c.get(f"/tenants/{acme}/saved-ideas/{idea['id']}", headers=h(bravo_token)).status_code == 404


def test_connections_follow_uploads(env):
    c, acme, _, _ = env
    assert c.get(f"/tenants/{acme}/connections", headers=h()).json() == []
    upload_ready(c, acme)
    rows = c.get(f"/tenants/{acme}/connections", headers=h()).json()
    assert len(rows) == 1
    assert rows[0]["id"] == "csv" and rows[0]["system"] == "csv"
    assert rows[0]["name"] == "Uploaded files" and rows[0]["status"] == "connected"
    assert rows[0]["lastSync"].endswith("Z")
    assert "x-stub" not in c.get(f"/tenants/{acme}/connections", headers=h()).headers


def test_usage_events_are_stored_and_capped(env):
    c, acme, bravo, url = env
    token, user_id = sign_in(c, acme)
    ok = {"name": "screen_viewed", "at": "2026-12-04T17:00:00Z", "props": {"screen": "overview"}}
    r = c.post(f"/tenants/{acme}/usage-events", json=ok, headers=h(token))
    assert r.status_code == 204, r.text
    assert "x-stub" not in r.headers
    assert c.post(f"/tenants/{acme}/usage-events", json=ok, headers=h()).status_code == 403
    assert c.post(f"/tenants/{acme}/usage-events", json={**ok, "name": "hacked"},
                  headers=h(token)).status_code == 422
    many = {**ok, "props": {f"k{i}": i for i in range(11)}}
    assert c.post(f"/tenants/{acme}/usage-events", json=many, headers=h(token)).status_code == 422
    long = {**ok, "props": {"screen": "x" * 101}}
    assert c.post(f"/tenants/{acme}/usage-events", json=long, headers=h(token)).status_code == 422
    other, _ = sign_in(c, bravo, email="sam@bravo.test")
    assert c.post(f"/tenants/{acme}/usage-events", json=ok, headers=h(other)).status_code == 404

    with db(url) as s:
        rows = list(s.scalars(select(UsageEvent).where(UsageEvent.tenant_id == uuid.UUID(acme))))
        assert len(rows) == 1
        assert rows[0].name == "screen_viewed"
        assert str(rows[0].user_id) == user_id
        assert rows[0].props == {"screen": "overview"}
        assert "question" not in rows[0].props


def test_usage_rate_limit(tmp_path):
    url = f"sqlite:///{tmp_path}/usage.db"
    settings = Settings(database_url=url, api_key=ADMIN, cors_origins=[], usage_hourly_limit=2)
    with TestClient(create_app(settings)) as c:
        acme = c.post("/tenants", json={"name": "Acme"}, headers=h()).json()["id"]
        token, _ = sign_in(c, acme)
        event = {"name": "app_opened", "at": "2026-12-04T17:00:00Z"}
        assert c.post(f"/tenants/{acme}/usage-events", json=event, headers=h(token)).status_code == 204
        assert c.post(f"/tenants/{acme}/usage-events", json=event, headers=h(token)).status_code == 204
        third = c.post(f"/tenants/{acme}/usage-events", json=event, headers=h(token))
        assert third.status_code == 429
