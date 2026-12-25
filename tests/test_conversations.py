"""Conversation endpoints C1 to C3 (Task 1.4)."""
import json
import sys
import uuid
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.conversation_state import purge_expired_conversations  # noqa: E402
from app.main import create_app  # noqa: E402
from app.mobile_schema import Conversation, Turn  # noqa: E402
from app.models import Conversation as ConversationRow  # noqa: E402
from app.models import ConversationTurn, Job, utcnow  # noqa: E402
from llm.client import LLMConfig  # noqa: E402

ADMIN = "admin-key"
PW = "correct horse battery"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
CASH_TODAY = "How much cash do we have today?"
HIRE_APRIL = "What if we hire two engineers in April at $120k a year each?"
MARCH_INSTEAD = "What about March instead?"


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


def action_reply(text):
    return json.dumps({"action": "reply", "text": text, "tool": None, "args": None})


def action_call(tool, args):
    return json.dumps({"action": "call", "text": None, "tool": tool, "args": args})


def chat_response(content):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    })


def scripted(contents):
    it = iter(contents)

    def handler(request: httpx.Request) -> httpx.Response:
        return chat_response(next(it))

    return httpx.MockTransport(handler)


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/conversations.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        yield c, acme, bravo, url


@pytest.fixture
def fake_llm(monkeypatch):
    import app.jobs as jobs_mod

    def use(contents):
        monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
            base_url="http://llm.test/v1", model="fake", transport=scripted(contents), timeout_seconds=5,
        ))

    return use


def upload_ready(c, tenant):
    for path in (SAMPLE, BALANCES):
        r = c.post(
            f"/tenants/{tenant}/actuals/upload",
            files={"file": (path.name, path.read_bytes(), "text/csv")},
            headers=h(),
        )
        assert r.status_code == 200, r.text


def start(c, tenant, token=ADMIN):
    r = c.post(f"/tenants/{tenant}/conversations", headers=h(token))
    assert r.status_code == 200, r.text
    Conversation.model_validate(r.json())
    assert "x-stub" not in {k.lower() for k in r.headers}
    return r.json()["id"]


def post_turn(c, tenant, cid, message, history=None, token=ADMIN):
    body = {"message": message}
    if history is not None:
        body["history"] = history
    r = c.post(f"/tenants/{tenant}/conversations/{cid}/turns", json=body, headers=h(token))
    assert r.status_code == 202, r.text
    turn = r.json()
    Turn.model_validate(turn)
    assert turn["status"] == "queued"
    assert turn["message"] == message
    assert "reply" not in turn
    return turn


def poll(c, tenant, cid, turn_id, token=ADMIN):
    r = c.get(f"/tenants/{tenant}/conversations/{cid}/turns/{turn_id}", headers=h(token))
    assert r.status_code == 200, r.text
    return r.json()


def db(url):
    return Session(create_engine(url))


def test_turns_need_the_model(env):
    c, acme, _, _ = env
    upload_ready(c, acme)
    cid = start(c, acme)
    r = c.post(f"/tenants/{acme}/conversations/{cid}/turns", json={"message": CASH_TODAY}, headers=h())
    assert r.status_code == 503
    assert "LLM_BASE_URL" not in r.text


def test_turn_queues_runs_and_polls(env, fake_llm):
    c, acme, _, url = env
    upload_ready(c, acme)
    fake_llm([
        action_call("get_numbers", {}),
        action_reply("Cash today is $721K."),
    ])
    cid = start(c, acme)
    queued = post_turn(c, acme, cid, CASH_TODAY)
    done = poll(c, acme, cid, queued["id"])
    assert done["status"] == "done", done
    assert done["message"] == CASH_TODAY
    assert "$721K" in done["reply"]["text"]
    assert done["reply"]["cards"]
    assert any(card["kind"] == "range" for card in done["reply"]["cards"])

    with db(url) as s:
        conv = s.get(ConversationRow, uuid.UUID(cid))
        turn = s.get(ConversationTurn, uuid.UUID(queued["id"]))
        job = s.get(Job, uuid.UUID(queued["id"]))
        assert turn.status == "done"
        assert turn.tool_calls == ["get_numbers"]
        assert turn.prompt_tokens == 22
        stored = str(turn.reply) + str(conv.scenario) + str(conv.results)
        assert CASH_TODAY not in stored
        assert "r1" in conv.results
        assert job.kind == "turn"


def test_follow_up_keeps_scenario_state(env, fake_llm):
    c, acme, _, url = env
    upload_ready(c, acme)
    fake_llm([
        action_call("run_scenario", {
            "adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-04"}],
        }),
        action_reply("Hiring in April leaves less cash at year end."),
    ])
    cid = start(c, acme)
    first = post_turn(c, acme, cid, HIRE_APRIL)
    first_done = poll(c, acme, cid, first["id"])
    assert first_done["status"] == "done", first_done

    fake_llm([
        action_call("modify_scenario", {"start": "2026-03"}),
        action_reply("Starting in March instead lowers year-end cash further."),
    ])
    second = post_turn(
        c, acme, cid, MARCH_INSTEAD,
        history=[
            {"role": "user", "text": HIRE_APRIL},
            {"role": "assistant", "text": first_done["reply"]["text"]},
        ],
    )
    second_done = poll(c, acme, cid, second["id"])
    assert second_done["status"] == "done", second_done

    with db(url) as s:
        conv = s.get(ConversationRow, uuid.UUID(cid))
        assert conv.scenario["scenarios"][0]["adjustments"][0]["start"] == "2026-03"
        stored = str(conv.scenario) + str(conv.results)
        assert HIRE_APRIL not in stored
        assert MARCH_INSTEAD not in stored


def test_model_down_fails_the_turn_in_plain_language(env, fake_llm, monkeypatch):
    import app.jobs as jobs_mod

    c, acme, _, _ = env
    upload_ready(c, acme)
    monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
        base_url="http://llm.test/v1", model="fake",
        transport=httpx.MockTransport(lambda req: httpx.Response(503, text="cold start")),
        timeout_seconds=1,
    ))
    cid = start(c, acme)
    queued = post_turn(c, acme, cid, CASH_TODAY)
    done = poll(c, acme, cid, queued["id"])
    assert done["status"] == "failed"
    assert done["error"] == "The assistant is temporarily unavailable. Try again shortly."
    assert "503" not in done["error"]
    assert "cold start" not in done["error"]


def test_stale_turn_expires_like_a_job(env, fake_llm):
    c, acme, _, url = env
    upload_ready(c, acme)
    fake_llm([action_reply("I'm here.")])
    cid = start(c, acme)
    queued = post_turn(c, acme, cid, "Hey Galton, you there?")
    with db(url) as s:
        job = s.get(Job, uuid.UUID(queued["id"]))
        job.status = "queued"
        job.created_at = utcnow() - timedelta(minutes=30)
        turn = s.get(ConversationTurn, uuid.UUID(queued["id"]))
        turn.status = "queued"
        turn.reply = None
        s.commit()
    stale = poll(c, acme, cid, queued["id"])
    assert stale["status"] == "failed"
    assert stale["error"]
    assert "Timed out" not in stale["error"]


def test_daily_turn_cap(tmp_path, fake_llm):
    url = f"sqlite:///{tmp_path}/cap.db"
    settings = Settings(database_url=url, api_key=ADMIN, cors_origins=[], turn_daily_limit=2)
    with TestClient(create_app(settings)) as c:
        acme = c.post("/tenants", json={"name": "Acme"}, headers=h()).json()["id"]
        upload_ready(c, acme)
        fake_llm([action_reply("One."), action_reply("Two.")])
        cid = start(c, acme)
        post_turn(c, acme, cid, "Hello")
        post_turn(c, acme, cid, "Still there?")
        third = c.post(
            f"/tenants/{acme}/conversations/{cid}/turns",
            json={"message": "Again"},
            headers=h(),
        )
        assert third.status_code == 429
        assert "limit" in third.json()["detail"].lower()


def test_expired_conversations_are_purged(env, fake_llm):
    c, acme, _, url = env
    upload_ready(c, acme)
    fake_llm([action_reply("I'm here.")])
    cid = start(c, acme)
    queued = post_turn(c, acme, cid, "Hey")
    poll(c, acme, cid, queued["id"])
    with db(url) as s:
        conv = s.get(ConversationRow, uuid.UUID(cid))
        conv.expires_at = utcnow() - timedelta(seconds=1)
        s.commit()
    assert c.get(
        f"/tenants/{acme}/conversations/{cid}/turns/{queued['id']}",
        headers=h(),
    ).status_code == 404
    removed = purge_expired_conversations(sessionmaker(bind=create_engine(url), expire_on_commit=False))
    assert removed == 1
    with db(url) as s:
        assert s.get(ConversationRow, uuid.UUID(cid)) is None
        assert s.get(ConversationTurn, uuid.UUID(queued["id"])) is None


def test_user_cannot_read_another_tenants_conversation(env, fake_llm):
    c, acme, bravo, _ = env
    upload_ready(c, acme)
    upload_ready(c, bravo)
    fake_llm([action_reply("I'm here.")])
    created = c.post(
        f"/tenants/{acme}/users",
        json={"email": "dana@acme.test", "firstName": "Dana", "password": PW},
        headers=h(),
    )
    assert created.status_code == 201, created.text
    token = c.post("/auth/sign-in", json={"email": "dana@acme.test", "password": PW}).json()["token"]
    cid = start(c, acme, token=token)
    queued = post_turn(c, acme, cid, "Hey", token=token)
    assert poll(c, acme, cid, queued["id"], token=token)["status"] == "done"
    other = start(c, bravo)
    assert c.post(
        f"/tenants/{bravo}/conversations/{cid}/turns",
        json={"message": "Hey"},
        headers=h(token),
    ).status_code == 404
    assert c.get(
        f"/tenants/{acme}/conversations/{other}/turns/{queued['id']}",
        headers=h(token),
    ).status_code == 404
    assert c.get(
        f"/tenants/{acme}/conversations/{cid}/turns/{uuid.uuid4()}",
        headers=h(token),
    ).status_code == 404
