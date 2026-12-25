"""Conversation agent loop (Task 1.2), against a fake model."""
import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.jobs import execute_job  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import Conversation, ConversationTurn, Job  # noqa: E402
from llm.agent import CLARIFY, LIMIT_REPLY  # noqa: E402
from llm.client import LLMConfig  # noqa: E402

ADMIN = "admin-key"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
HIRE_APRIL = "What if we hire two engineers in April at $120k a year each?"
MARCH_INSTEAD = "What about March instead?"
CASH_TODAY = "How much cash do we have today?"
HELLO = "Hey Galton, you there?"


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
    url = f"sqlite:///{tmp_path}/agent.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        for path in (SAMPLE, BALANCES):
            r = c.post(f"/tenants/{acme}/actuals/upload",
                       files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
            assert r.status_code == 200, r.text
        yield c, acme, url


def use_model(monkeypatch, contents):
    import app.jobs as jobs_mod

    transport = scripted(contents)
    monkeypatch.setattr(jobs_mod, "llm_config", lambda: LLMConfig(
        base_url="http://llm.test/v1", model="fake", transport=transport, timeout_seconds=5,
    ))


def db(url):
    return Session(create_engine(url))


def sessions(url):
    return sessionmaker(bind=create_engine(url), expire_on_commit=False)


def queue_turn(url, tenant, message, **extra):
    job_id = uuid.uuid4()
    request = {"message": message, "history": extra.pop("history", []), **extra}
    with db(url) as s:
        s.add(Job(id=job_id, tenant_id=uuid.UUID(tenant), kind="turn", request=request))
        s.commit()
    execute_job(sessions(url), job_id)
    with db(url) as s:
        job = s.get(Job, job_id)
        return job


def test_direct_reply_needs_no_tools(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, [action_reply("I'm here. What would you like to look at?")])
    job = queue_turn(url, acme, HELLO)
    assert job.status == "done", job.error
    assert job.result["tool_calls"] == []
    assert job.result["reply"]["text"].startswith("I'm here")
    assert job.result["prompt_tokens"] == 11
    assert job.result["completion_tokens"] == 7


def test_one_tool_call_then_reply(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, [
        action_call("get_numbers", {}),
        action_reply("Cash today is $721K."),
    ])
    job = queue_turn(url, acme, CASH_TODAY)
    assert job.status == "done", job.error
    assert job.result["tool_calls"] == ["get_numbers"]
    assert job.result["results"]["r1"]["cash_today_money"] == "$721K"
    assert "$721K" in job.result["reply"]["text"]
    assert job.result["reply"]["cards"]
    assert any(card["kind"] == "range" for card in job.result["reply"]["cards"])
    assert job.result["prompt_tokens"] == 22


def test_mismatched_number_regenerates_once(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, [
        action_call("get_numbers", {}),
        action_reply("Cash today is $999K."),
        action_reply("Cash today is $721K."),
    ])
    job = queue_turn(url, acme, CASH_TODAY)
    assert job.status == "done", job.error
    assert job.result["reply"]["text"] == "Cash today is $721K."
    assert job.result["prompt_tokens"] == 33


def test_mismatched_number_falls_back_to_cards(env, monkeypatch):
    from llm.verify import FALLBACK

    _, acme, url = env
    use_model(monkeypatch, [
        action_call("get_numbers", {}),
        action_reply("Cash today is $999K."),
        action_reply("Cash today is $888K."),
    ])
    job = queue_turn(url, acme, CASH_TODAY)
    assert job.status == "done", job.error
    assert job.result["reply"]["text"] == FALLBACK
    assert job.result["reply"]["cards"]
    assert "$999K" not in str(job.result["reply"]["cards"])
    assert "$888K" not in str(job.result["reply"]["cards"])


def test_follow_up_uses_modify_scenario(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, [
        action_call("run_scenario", {
            "adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-04"}],
        }),
        action_reply("Hiring in April leaves less cash at year end."),
    ])
    first = queue_turn(url, acme, HIRE_APRIL)
    assert first.status == "done", first.error
    assert first.result["scenario"]["scenarios"][0]["adjustments"][0]["start"] == "2026-04"

    use_model(monkeypatch, [
        action_call("modify_scenario", {"start": "2026-03"}),
        action_reply("Starting in March instead lowers year-end cash further."),
    ])
    second = queue_turn(
        url, acme, MARCH_INSTEAD,
        history=[
            {"role": "user", "text": HIRE_APRIL},
            {"role": "assistant", "text": first.result["reply"]["text"]},
        ],
        scenario=first.result["scenario"],
        results=first.result["results"],
    )
    assert second.status == "done", second.error
    assert second.result["tool_calls"] == ["modify_scenario"]
    adj = second.result["scenario"]["scenarios"][0]["adjustments"][0]
    assert adj["start"] == "2026-03"
    assert adj["value"] == 20000
    assert adj["line"] == "opex"


def test_bad_tool_argument_then_correction(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, [
        action_call("get_numbers", {"horizon": "weekly"}),
        action_call("get_numbers", {"horizon": "3m"}),
        action_reply("Cash in 3 months is most likely $910K."),
    ])
    job = queue_turn(url, acme, "What's cash in 3 months?")
    assert job.status == "done", job.error
    assert job.result["tool_calls"] == ["get_numbers", "get_numbers"]
    assert any(item.get("cash", {}).get("p50_money") == "$910K" for item in job.result["results"].values())


def test_step_limit_stops_further_tool_calls(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, [action_call("get_numbers", {})] * 8)
    job = queue_turn(url, acme, "Keep looking everything up")
    assert job.status == "done", job.error
    assert job.result["tool_calls"] == ["get_numbers"] * 6
    assert job.result["reply"]["text"] == LIMIT_REPLY


def test_unusable_model_output_asks_a_clarifying_question(env, monkeypatch):
    _, acme, url = env
    use_model(monkeypatch, ["this is not json", '{"action":"dance"}'])
    job = queue_turn(url, acme, "???")
    assert job.status == "done", job.error
    assert job.result["reply"]["text"] == CLARIFY
    assert job.result["tool_calls"] == []


def test_turn_saves_tokens_and_tool_names_without_logging_text(env, monkeypatch, caplog):
    _, acme, url = env
    conv_id = uuid.uuid4()
    turn_id = uuid.uuid4()
    with db(url) as s:
        s.add(Conversation(
            id=conv_id, tenant_id=uuid.UUID(acme), scenario={}, results={},
            expires_at=datetime.now(timezone.utc),
        ))
        s.add(ConversationTurn(id=turn_id, conversation_id=conv_id, status="queued"))
        s.commit()

    secret = "SECRET_OWNER_MESSAGE_cash_today_please"
    use_model(monkeypatch, [
        action_call("get_numbers", {}),
        action_reply("Cash today is $721K."),
    ])
    with caplog.at_level(logging.DEBUG):
        job = queue_turn(url, acme, secret, conversation_id=str(conv_id), turn_id=str(turn_id))
    assert job.status == "done", job.error
    assert secret not in caplog.text
    assert "get_numbers" in caplog.text

    with db(url) as s:
        row = s.get(ConversationTurn, turn_id)
        assert row.status == "done"
        assert row.tool_calls == ["get_numbers"]
        assert row.prompt_tokens == 22
        assert row.completion_tokens == 14
        assert row.reply["text"]
        stored = str(row.reply) + str(s.get(Conversation, conv_id).scenario) + str(s.get(Conversation, conv_id).results)
        assert secret not in stored
        conv = s.get(Conversation, conv_id)
        assert "r1" in conv.results
        assert conv.results["r1"]["cash_today_money"] == "$721K"
