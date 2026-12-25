"""Conversation tables and request validation from Task 0.2."""
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.mobile_schema import Reply  # noqa: E402
from app.models import Conversation as ConversationRow  # noqa: E402

ADMIN = "admin-key"


def h(key=ADMIN):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def env(tmp_path):
    url = f"sqlite:///{tmp_path}/conversations.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        t = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        yield c, t, url


def key(c, kind, tenant_id=None):
    r = c.post("/admin/keys", json={"name": "t", "kind": kind, "tenant_id": tenant_id}, headers=h())
    return r.json()["key"]


def test_new_tables_exist(env):
    _, _, url = env
    names = set(inspect(create_engine(url)).get_table_names())
    assert {"conversations", "conversation_turns"} <= names
    conv_cols = {c["name"] for c in inspect(create_engine(url)).get_columns("conversations")}
    turn_cols = {c["name"] for c in inspect(create_engine(url)).get_columns("conversation_turns")}
    assert {"id", "tenant_id", "user_id", "created_at", "scenario", "results", "expires_at"} <= conv_cols
    assert {"id", "conversation_id", "status", "reply", "error", "tool_calls",
            "prompt_tokens", "completion_tokens", "created_at"} <= turn_cols
    assert "message" not in turn_cols


def test_start_conversation_sets_expiry(env):
    c, t, url = env
    started = c.post(f"/tenants/{t}/conversations", headers=h())
    assert started.status_code == 200, started.text
    cid = started.json()["id"]
    with Session(create_engine(url)) as db:
        conv = db.get(ConversationRow, uuid.UUID(cid))
        assert conv is not None and conv.expires_at is not None


def test_models_accept_every_card_kind():
    Reply.model_validate({
        "text": "Here's what I found:",
        "cards": [
            {"kind": "range", "resultId": "r1",
             "range": {"p10": 1, "p50": 2, "p90": 3, "unit": "usd"},
             "rangeLabel": "Cash at the end of March 2027"},
            {"kind": "comparison", "resultIds": ["r1", "r2"],
             "rows": [{"label": "Hire 2", "value": "$1.5M"}]},
            {"kind": "metrics", "metrics": [
                {"id": "revenue", "label": "Revenue", "value": 200000, "unit": "usd"}
            ]},
        ],
        "suggestions": ["What about April instead?"],
    })
    with pytest.raises(Exception):
        Reply.model_validate({"text": "x", "cards": [{"kind": "other"}], "suggestions": []})


def test_turn_rejects_long_history_and_empty_message(env):
    c, t, _ = env
    cid = c.post(f"/tenants/{t}/conversations", headers=h()).json()["id"]
    empty = c.post(f"/tenants/{t}/conversations/{cid}/turns", json={"message": ""}, headers=h())
    assert empty.status_code == 422
    history = [{"role": "user", "text": f"m{i}"} for i in range(13)]
    too_long = c.post(
        f"/tenants/{t}/conversations/{cid}/turns",
        json={"message": "Hi", "history": history},
        headers=h(),
    )
    assert too_long.status_code == 422


def test_conversation_routes_keep_tenant_isolation(env):
    c, acme, _ = env
    bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
    acme_key = key(c, "tenant", acme)
    cid = c.post(f"/tenants/{acme}/conversations", headers=h(acme_key)).json()["id"]

    assert c.post(f"/tenants/{bravo}/conversations", headers=h(acme_key)).status_code == 404
    assert c.post(
        f"/tenants/{bravo}/conversations/{cid}/turns",
        json={"message": "Cash today?"},
        headers=h(acme_key),
    ).status_code == 404
    assert c.get(
        f"/tenants/{bravo}/conversations/{cid}/turns/{uuid.uuid4()}",
        headers=h(acme_key),
    ).status_code == 404
    assert c.post(f"/tenants/{acme}/conversations").status_code == 401

    other = c.post(f"/tenants/{bravo}/conversations", headers=h()).json()["id"]
    assert c.post(
        f"/tenants/{acme}/conversations/{other}/turns",
        json={"message": "Cash today?"},
        headers=h(acme_key),
    ).status_code == 404
    assert c.get(
        f"/tenants/{acme}/conversations/{cid}/turns/{uuid.uuid4()}",
        headers=h(acme_key),
    ).status_code == 404
