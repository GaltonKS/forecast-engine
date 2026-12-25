"""Isolation and security pass (Task 2.1).

A user session from tenant A that asks for tenant B gets the same 404 as a
tenant that does not exist, and B's data stays untouched. Routes must not
log passwords, tokens, or financial figures.
"""
import logging
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import (  # noqa: E402
    Actual,
    BaselineForecast,
    Conversation,
    ConversationTurn,
    DeviceToken,
    Forecast,
    Job,
    SavedIdea,
    Tenant,
    TenantProfile,
    UsageEvent,
    User,
)
from llm.client import LLMConfig  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
FIGURE = "79154.4"  # first amount in the sample income statement
HIRE = "What if we hire two engineers in March at $120k a year each?"
PUSH = "ExponentPushToken[bravo-device-token]"


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/isolation.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        yield c, acme, bravo, url


@pytest.fixture
def fake_llm(monkeypatch):
    import app.jobs as jobs_mod
    from llm.client import LLMConfig
    from llm.evals import fake_transport

    monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
        base_url="http://llm.test/v1", model="fake", transport=fake_transport(), timeout_seconds=1))


def db(url):
    return Session(create_engine(url))


def add_user(c, tenant, email, password=PW):
    r = c.post(f"/tenants/{tenant}/users",
               json={"email": email, "firstName": "Sam", "password": password}, headers=h())
    assert r.status_code == 201, r.text
    return r.json()


def sign_in(c, email, password=PW):
    r = c.post("/auth/sign-in", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["token"]


def upload_ready(c, tenant):
    for path in (SAMPLE, BALANCES):
        r = c.post(f"/tenants/{tenant}/actuals/upload",
                   files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
        assert r.status_code == 200, r.text


def seed_bravo(c, bravo, fake_llm):
    upload_ready(c, bravo)
    add_user(c, bravo, "bea@bravo.test")
    token = sign_in(c, "bea@bravo.test")
    asked = c.post(f"/tenants/{bravo}/questions", json={"question": HIRE}, headers=h(token))
    assert asked.status_code == 202, asked.text
    job = c.get(f"/tenants/{bravo}/questions/{asked.json()['id']}", headers=h(token)).json()
    assert job["status"] == "done", job
    saved = c.post(f"/tenants/{bravo}/saved-ideas", json={"jobId": job["id"]}, headers=h(token))
    assert saved.status_code == 201, saved.text
    event = {"name": "app_opened", "at": "2026-12-04T17:00:00Z", "props": {"screen": "overview"}}
    assert c.post(f"/tenants/{bravo}/usage-events", json=event, headers=h(token)).status_code == 204
    assert c.post(f"/tenants/{bravo}/device-tokens",
                  json={"token": PUSH, "platform": "ios"}, headers=h(token)).status_code == 204
    started = c.post(f"/tenants/{bravo}/conversations", headers=h(token))
    assert started.status_code == 200, started.text
    turn = c.post(
        f"/tenants/{bravo}/conversations/{started.json()['id']}/turns",
        json={"message": "How much cash do we have today?"},
        headers=h(token),
    )
    assert turn.status_code == 202, turn.text
    cfg = {"accentColor": "#1A6B5C", "headlineMetrics": ["revenue"], "panels": ["cash"],
           "starterQuestions": ["Can we hire?"], "cashSafetyLine": 40000}
    assert c.put(f"/tenants/{bravo}/config", json=cfg, headers=h()).status_code == 200
    return {
        "token": token,
        "job_id": job["id"],
        "idea_id": saved.json()["id"],
        "forecast_id": c.get(f"/tenants/{bravo}/forecasts", headers=h()).json()[0]["id"],
        "conversation_id": started.json()["id"],
        "turn_id": turn.json()["id"],
    }


def snapshot(url, tenant_id):
    tid = uuid.UUID(tenant_id)
    with db(url) as s:
        tenant = s.get(Tenant, tid)
        profile = s.get(TenantProfile, tid)
        baseline = s.get(BaselineForecast, tid)
        return {
            "name": tenant.name,
            "users": s.scalar(select(func.count()).select_from(User).where(User.tenant_id == tid)),
            "actuals": s.scalar(select(func.count()).select_from(Actual).where(Actual.tenant_id == tid)),
            "actual_sum": str(s.scalar(select(func.sum(Actual.amount)).where(Actual.tenant_id == tid))),
            "forecasts": s.scalar(select(func.count()).select_from(Forecast).where(Forecast.tenant_id == tid)),
            "jobs": s.scalar(select(func.count()).select_from(Job).where(Job.tenant_id == tid)),
            "ideas": s.scalar(select(func.count()).select_from(SavedIdea).where(SavedIdea.tenant_id == tid)),
            "events": s.scalar(select(func.count()).select_from(UsageEvent).where(UsageEvent.tenant_id == tid)),
            "devices": s.scalar(select(func.count()).select_from(DeviceToken).where(DeviceToken.tenant_id == tid)),
            "conversations": s.scalar(select(func.count()).select_from(Conversation).where(Conversation.tenant_id == tid)),
            "turns": s.scalar(
                select(func.count()).select_from(ConversationTurn).join(Conversation).where(Conversation.tenant_id == tid)
            ),
            "profile": None if profile is None else (profile.config, str(profile.cash_safety_line)),
            "baseline": None if baseline is None else str(baseline.forecast_id),
        }


def tenant_calls(bravo, ids):
    missing = str(uuid.uuid4())
    return [
        ("get", f"/tenants/{bravo}", None, None),
        ("get", f"/tenants/{bravo}/config", None, None),
        ("put", f"/tenants/{bravo}/config",
         {"headlineMetrics": ["revenue"], "panels": ["cash"], "starterQuestions": ["x"]}, None),
        ("get", f"/tenants/{bravo}/overview", None, None),
        ("get", f"/tenants/{bravo}/cash-forecast", None, None),
        ("post", f"/tenants/{bravo}/baseline/refresh", None, None),
        ("post", f"/tenants/{bravo}/users",
         {"email": "intruder@bravo.test", "firstName": "Pat", "password": PW}, None),
        ("post", f"/tenants/{bravo}/questions", {"question": HIRE}, None),
        ("get", f"/tenants/{bravo}/questions/{ids['job_id']}", None, None),
        ("post", f"/tenants/{bravo}/conversations", None, None),
        ("post", f"/tenants/{bravo}/conversations/{ids['conversation_id']}/turns", {"message": HIRE}, None),
        ("get", f"/tenants/{bravo}/conversations/{ids['conversation_id']}/turns/{ids['turn_id']}", None, None),
        ("get", f"/tenants/{bravo}/saved-ideas", None, None),
        ("get", f"/tenants/{bravo}/saved-ideas/{ids['idea_id']}", None, None),
        ("post", f"/tenants/{bravo}/saved-ideas", {"jobId": ids["job_id"]}, None),
        ("get", f"/tenants/{bravo}/connections", None, None),
        ("post", f"/tenants/{bravo}/usage-events",
         {"name": "app_opened", "at": "2026-12-04T17:00:00Z"}, None),
        ("post", f"/tenants/{bravo}/device-tokens",
         {"token": PUSH, "platform": "ios"}, None),
        ("post", f"/tenants/{bravo}/device-tokens/forget", {"token": PUSH}, None),
        ("get", f"/tenants/{bravo}/actuals/monthly", None, None),
        ("get", f"/tenants/{bravo}/actuals/balances", None, None),
        ("post", f"/tenants/{bravo}/actuals/upload", None,
         {"file": ("d.csv", SAMPLE.read_bytes(), "text/csv")}),
        ("get", f"/tenants/{bravo}/forecasts", None, None),
        ("get", f"/tenants/{bravo}/forecasts/{ids['forecast_id']}", None, None),
        ("post", f"/tenants/{bravo}/forecasts", {}, None),
        ("get", f"/tenants/{bravo}/jobs", None, None),
        ("get", f"/tenants/{bravo}/jobs/{ids['job_id']}", None, None),
        ("post", f"/tenants/{bravo}/forecast-jobs", {}, None),
        ("post", f"/tenants/{bravo}/scenario-jobs", {"scenarios": []}, None),
        ("post", f"/tenants/{bravo}/query", {"prompt": HIRE}, None),
        ("get", f"/tenants/{bravo}/saved-ideas/{missing}", None, None),
    ]


def call(c, method, path, body, files, token):
    kw = {"headers": h(token)}
    if body is not None:
        kw["json"] = body
    if files is not None:
        kw["files"] = files
    return getattr(c, method)(path, **kw)


def openapi_ops(c):
    paths = c.get("/openapi.json").json()["paths"]
    ops = set()
    for path, methods in paths.items():
        for method in methods:
            if method in ("get", "post", "put", "patch", "delete"):
                ops.add((method, path))
    return ops


def test_every_route_is_covered(env):
    c, _, _, _ = env
    covered = {
        ("get", "/health"),
        ("post", "/auth/sign-in"),
        ("post", "/auth/sign-out"),
        ("post", "/tenants"),
        ("get", "/tenants/{tenant_id}"),
        ("post", "/admin/keys"),
        ("get", "/admin/keys"),
        ("delete", "/admin/keys/{key_id}"),
        ("get", "/tenants/{tenant_id}/config"),
        ("put", "/tenants/{tenant_id}/config"),
        ("get", "/tenants/{tenant_id}/overview"),
        ("get", "/tenants/{tenant_id}/cash-forecast"),
        ("post", "/tenants/{tenant_id}/baseline/refresh"),
        ("post", "/tenants/{tenant_id}/users"),
        ("post", "/tenants/{tenant_id}/questions"),
        ("get", "/tenants/{tenant_id}/questions/{job_id}"),
        ("post", "/tenants/{tenant_id}/conversations"),
        ("post", "/tenants/{tenant_id}/conversations/{conversation_id}/turns"),
        ("get", "/tenants/{tenant_id}/conversations/{conversation_id}/turns/{turn_id}"),
        ("get", "/tenants/{tenant_id}/saved-ideas"),
        ("get", "/tenants/{tenant_id}/saved-ideas/{idea_id}"),
        ("post", "/tenants/{tenant_id}/saved-ideas"),
        ("get", "/tenants/{tenant_id}/connections"),
        ("post", "/tenants/{tenant_id}/usage-events"),
        ("post", "/tenants/{tenant_id}/device-tokens"),
        ("post", "/tenants/{tenant_id}/device-tokens/forget"),
        ("get", "/tenants/{tenant_id}/actuals/monthly"),
        ("get", "/tenants/{tenant_id}/actuals/balances"),
        ("post", "/tenants/{tenant_id}/actuals/upload"),
        ("get", "/tenants/{tenant_id}/forecasts"),
        ("get", "/tenants/{tenant_id}/forecasts/{forecast_id}"),
        ("post", "/tenants/{tenant_id}/forecasts"),
        ("get", "/tenants/{tenant_id}/jobs"),
        ("get", "/tenants/{tenant_id}/jobs/{job_id}"),
        ("post", "/tenants/{tenant_id}/forecast-jobs"),
        ("post", "/tenants/{tenant_id}/scenario-jobs"),
        ("post", "/tenants/{tenant_id}/query"),
    }
    assert openapi_ops(c) == covered


def test_user_session_cannot_reach_another_tenant(env, fake_llm):
    c, acme, bravo, url = env
    add_user(c, acme, "sam@acme.test")
    token = sign_in(c, "sam@acme.test")
    ids = seed_bravo(c, bravo, fake_llm)
    before = snapshot(url, bravo)

    for method, path, body, files in tenant_calls(bravo, ids):
        r = call(c, method, path, body, files, token)
        assert r.status_code == 404, (method, path, r.status_code, r.text)
        assert FIGURE not in r.text
        assert "Bravo" not in r.text
        assert ids["idea_id"] not in r.text
        assert HIRE not in r.text

    assert snapshot(url, bravo) == before
    # Bravo's own session still sees the seeded data.
    assert c.get(f"/tenants/{bravo}/saved-ideas", headers=h(ids["token"])).json()[0]["id"] == ids["idea_id"]


def test_user_cannot_read_bravo_ids_through_own_tenant(env, fake_llm):
    c, acme, bravo, url = env
    add_user(c, acme, "sam@acme.test")
    token = sign_in(c, "sam@acme.test")
    ids = seed_bravo(c, bravo, fake_llm)
    before = snapshot(url, bravo)
    for path in (
        f"/tenants/{acme}/questions/{ids['job_id']}",
        f"/tenants/{acme}/saved-ideas/{ids['idea_id']}",
        f"/tenants/{acme}/forecasts/{ids['forecast_id']}",
        f"/tenants/{acme}/jobs/{ids['job_id']}",
        f"/tenants/{acme}/conversations/{ids['conversation_id']}/turns/{ids['turn_id']}",
    ):
        r = c.get(path, headers=h(token))
        # jobs stay server-only even on the caller's own tenant
        if "/jobs/" in path:
            assert r.status_code == 403, (path, r.status_code)
        else:
            assert r.status_code == 404, (path, r.status_code, r.text)
    assert snapshot(url, bravo) == before


def test_non_tenant_routes_reject_a_user_session(env):
    c, acme, _, _ = env
    add_user(c, acme, "sam@acme.test")
    token = sign_in(c, "sam@acme.test")
    assert c.get("/health").status_code == 200
    assert c.post("/tenants", json={"name": "Mine"}, headers=h(token)).status_code == 403
    assert c.get("/admin/keys", headers=h(token)).status_code == 403
    created = c.post("/admin/keys", json={"name": "x", "kind": "service"}, headers=h(token))
    assert created.status_code == 403
    key_id = c.post("/admin/keys", json={"name": "svc", "kind": "service"}, headers=h()).json()["id"]
    assert c.delete(f"/admin/keys/{key_id}", headers=h(token)).status_code == 403
    assert c.post("/auth/sign-out", headers=h(token)).status_code == 204
    assert c.get(f"/tenants/{acme}/config", headers=h(token)).status_code == 401


def test_routes_do_not_log_secrets_or_figures(env, fake_llm, caplog):
    c, acme, bravo, _ = env
    add_user(c, acme, "sam@acme.test")
    token = sign_in(c, "sam@acme.test")
    ids = seed_bravo(c, bravo, fake_llm)

    with caplog.at_level(logging.DEBUG):
        bad = c.post("/auth/sign-in", json={"email": "sam@acme.test", "password": "wrong-password-xyz"})
        assert bad.status_code == 401
        assert PW not in bad.text and "wrong-password-xyz" not in bad.text
        good = c.post("/auth/sign-in", json={"email": "sam@acme.test", "password": PW})
        assert good.status_code == 200
        fresh = good.json()["token"]
        upload_ready(c, acme)
        overview = c.get(f"/tenants/{acme}/overview", headers=h(fresh))
        assert overview.status_code == 200, overview.text
        asked = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h(fresh))
        assert asked.status_code == 202, asked.text
        done = c.get(f"/tenants/{acme}/questions/{asked.json()['id']}", headers=h(fresh)).json()
        assert done["status"] == "done", done
        saved = c.post(f"/tenants/{acme}/saved-ideas", json={"jobId": done["id"]}, headers=h(fresh))
        assert saved.status_code == 201, saved.text
        event = {"name": "question_asked", "at": "2026-12-04T17:00:00Z", "props": {"screen": "ask"}}
        assert c.post(f"/tenants/{acme}/usage-events", json=event, headers=h(fresh)).status_code == 204
        assert c.get(f"/tenants/{bravo}/overview", headers=h(fresh)).status_code == 404
        assert c.post("/auth/sign-out", headers=h(fresh)).status_code == 204
        again = c.post("/auth/sign-in", json={"email": "sam@acme.test", "password": PW}).json()["token"]
        acme_push = "ExponentPushToken[acme-device-token]"
        assert c.post(f"/tenants/{acme}/device-tokens",
                      json={"token": acme_push, "platform": "ios"}, headers=h(again)).status_code == 204
        assert c.post(f"/tenants/{acme}/device-tokens/forget",
                      json={"token": acme_push}, headers=h(again)).status_code == 204

    logged = caplog.text
    secrets = [PW, "wrong-password-xyz", ADMIN, token, fresh, ids["token"], FIGURE, HIRE, "40000",
               PUSH, "ExponentPushToken[acme-device-token]"]
    for secret in secrets:
        assert secret not in logged, secret


def action_reply(text):
    import json
    return json.dumps({"action": "reply", "text": text, "tool": None, "args": None})


def action_call(tool, args):
    import json
    return json.dumps({"action": "call", "text": None, "tool": tool, "args": args})


def use_turn_model(monkeypatch, contents):
    import httpx
    import app.jobs as jobs_mod

    it = iter(contents)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": next(it)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
        base_url="http://llm.test/v1", model="fake", transport=httpx.MockTransport(handler), timeout_seconds=5,
    ))


def test_turn_cannot_use_another_tenants_result_ids(env, monkeypatch):
    c, acme, bravo, url = env
    add_user(c, acme, "sam@acme.test")
    token = sign_in(c, "sam@acme.test")
    upload_ready(c, acme)
    upload_ready(c, bravo)
    use_turn_model(monkeypatch, [
        action_call("run_scenario", {
            "adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-03"}],
        }),
        action_reply("Hiring in March leaves less cash at year end."),
        action_call("explain_assumptions", {"result_id": "r1"}),
        action_reply("I couldn't find that result."),
    ])
    bravo_cid = c.post(f"/tenants/{bravo}/conversations", headers=h()).json()["id"]
    bravo_turn = c.post(
        f"/tenants/{bravo}/conversations/{bravo_cid}/turns",
        json={"message": HIRE},
        headers=h(),
    ).json()
    bravo_done = c.get(
        f"/tenants/{bravo}/conversations/{bravo_cid}/turns/{bravo_turn['id']}",
        headers=h(),
    ).json()
    assert bravo_done["status"] == "done", bravo_done

    acme_cid = c.post(f"/tenants/{acme}/conversations", headers=h(token)).json()["id"]
    acme_turn = c.post(
        f"/tenants/{acme}/conversations/{acme_cid}/turns",
        json={"message": "Explain result r1"},
        headers=h(token),
    ).json()
    acme_done = c.get(
        f"/tenants/{acme}/conversations/{acme_cid}/turns/{acme_turn['id']}",
        headers=h(token),
    ).json()
    assert acme_done["status"] == "done", acme_done
    job = c.get(f"/tenants/{acme}/jobs/{acme_turn['id']}", headers=h()).json()
    payload = job.get("result") or {}
    assert payload.get("tool_trace") == [{"name": "explain_assumptions", "args": {"result_id": "r1"}}]
    assert payload.get("results") == {}
    assert acme_done["reply"]["cards"] == []
    assert "$1.5M" not in acme_done["reply"]["text"]
    assert FIGURE not in str(acme_done)
    assert "1505351" not in str(payload)


def test_questions_still_work_for_older_app_builds(env, fake_llm):
    c, acme, _, _ = env
    add_user(c, acme, "sam@acme.test")
    token = sign_in(c, "sam@acme.test")
    upload_ready(c, acme)
    asked = c.post(f"/tenants/{acme}/questions", json={"question": HIRE}, headers=h(token))
    assert asked.status_code == 202, asked.text
    done = c.get(f"/tenants/{acme}/questions/{asked.json()['id']}", headers=h(token)).json()
    assert done["status"] == "done", done
    assert done["result"]["answer"]
