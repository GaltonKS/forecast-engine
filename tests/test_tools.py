"""Conversation tools (Task 1.1): tenant-scoped, deterministic, compact results."""
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from llm.answer import money  # noqa: E402
from llm.tools import NOT_FOUND, ToolState, call_tool, tool_schemas  # noqa: E402

ADMIN = "admin-key"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
HIRE = {
    "adjustments": [{
        "line": "opex", "kind": "add", "value": 20000, "start": "2026-03",
        "label": "Hire two engineers",
    }]
}


def h(token=ADMIN):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tools")
    url = f"sqlite:///{tmp}/tools.db"
    with TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[]))) as c:
        acme = c.post("/tenants", json={"name": "Acme Plumbing"}, headers=h()).json()["id"]
        bravo = c.post("/tenants", json={"name": "Bravo"}, headers=h()).json()["id"]
        empty = c.post("/tenants", json={"name": "Empty"}, headers=h()).json()["id"]
        for tenant in (acme, bravo):
            for path in (SAMPLE, BALANCES):
                r = c.post(f"/tenants/{tenant}/actuals/upload",
                           files={"file": (path.name, path.read_bytes(), "text/csv")}, headers=h())
                assert r.status_code == 200, r.text
        yield url, acme, bravo, empty


def db(url):
    return Session(create_engine(url))


def run(url, tenant, state, name, args=None):
    with db(url) as s:
        return call_tool(s, uuid.UUID(tenant), state, name, args)


def test_tool_schemas_cover_the_six_tools():
    names = [t["name"] for t in tool_schemas()]
    assert names == [
        "get_numbers", "get_books_detail", "run_scenario",
        "modify_scenario", "compare_scenarios", "explain_assumptions",
    ]


def test_each_tool_is_deterministic_on_sample_data(env):
    url, acme, _, _ = env
    state = ToolState(uuid.UUID(acme))

    numbers = run(url, acme, state, "get_numbers", {})
    assert "error" not in numbers, numbers
    assert numbers["id"] == "r1"
    assert numbers["cash_today"] == pytest.approx(720708.19)
    assert numbers["cash_today_money"] == "$721K"
    assert numbers["cash"]["p50_money"] == "$910K"
    assert numbers["cash"]["p10_money"] == "$899K"
    assert numbers["cash"]["p90_money"] == "$920K"
    assert numbers["ending_cash_12m"]["p50_money"] == "$1.7M"
    by_id = {m["id"]: m for m in numbers["metrics"]}
    assert by_id["revenue"]["money"] == "$200K"
    assert by_id["receivables"]["money"] == "$204K"
    assert by_id["payables"]["money"] == "$89K"
    assert by_id["grossMargin"]["percent"] == "82.7%" or by_id["grossMargin"]["value"] == pytest.approx(82.7, abs=0.05)

    again = run(url, acme, ToolState(uuid.UUID(acme)), "get_numbers", {"horizon": "3m"})
    assert again["cash"]["p50"] == numbers["cash"]["p50"]
    assert again["cash_today"] == numbers["cash_today"]

    books = run(url, acme, state, "get_books_detail", {"category": "receivables"})
    assert books["total"] == pytest.approx(204078.4)
    assert books["total_money"] == "$204K"
    hosting = run(url, acme, state, "get_books_detail", {"account": "Hosting"})
    assert hosting["total"] == pytest.approx(28596.21)
    assert hosting["total_money"] == "$29K"
    hosting_again = run(url, acme, ToolState(uuid.UUID(acme)), "get_books_detail", {"account": "Hosting"})
    assert hosting_again["total"] == hosting["total"]

    hired = run(url, acme, state, "run_scenario", HIRE)
    assert "error" not in hired, hired
    assert hired["scenarios"][0]["ending_cash"]["p50_money"] == "$1.5M"
    assert hired["baseline_ending_cash"]["p50_money"] == "$1.7M"
    assert money(abs(hired["scenarios"][0]["ending_cash"]["p50"] - hired["baseline_ending_cash"]["p50"])) == "$187K"
    hired_again = run(url, acme, ToolState(uuid.UUID(acme)), "run_scenario", HIRE)
    assert hired_again["scenarios"][0]["ending_cash"]["p50"] == hired["scenarios"][0]["ending_cash"]["p50"]

    explained = run(url, acme, state, "explain_assumptions", {})
    assert "error" not in explained, explained
    assert explained["adjustments"][0]["value"] == 20000
    assert explained["adjustments"][0]["start"] == "2026-03"
    assert explained["drivers"]

    two = run(url, acme, state, "run_scenario", {
        "scenarios": [
            {"name": "Hire 2", "adjustments": [{"line": "opex", "value": 20000, "start": "2026-03"}]},
            {"name": "Hire 4", "adjustments": [{"line": "opex", "value": 40000, "start": "2026-03"}]},
        ]
    })
    assert "error" not in two, two
    compared = run(url, acme, state, "compare_scenarios", {"result_ids": [two["id"]]})
    assert "error" not in compared, compared
    labels = [row["label"] for row in compared["rows"]]
    assert "Hire 2" in labels and "Hire 4" in labels
    hire4 = next(sc for sc in two["scenarios"] if sc["name"] == "Hire 4")
    assert hire4["ending_cash"]["p50_money"] == "$1.3M"


def test_modify_scenario_keeps_the_rest(env):
    url, acme, _, _ = env
    state = ToolState(uuid.UUID(acme))
    hired = run(url, acme, state, "run_scenario", {
        "name": "Hire two",
        "adjustments": [{
            "line": "opex", "kind": "add", "timing": "monthly",
            "value": 20000, "start": "2026-04", "label": "Hire two engineers",
        }],
    })
    assert "error" not in hired, hired
    moved = run(url, acme, state, "modify_scenario", {"start": "2026-03"})
    assert "error" not in moved, moved
    adj = moved["scenario"]["scenarios"][0]["adjustments"][0]
    assert adj["start"] == "2026-03"
    assert adj["value"] == 20000
    assert adj["line"] == "opex"
    assert adj["kind"] == "add"
    assert adj["label"] == "Hire two engineers"
    assert moved["scenarios"][0]["ending_cash"]["p50_money"] == "$1.5M"

    cheaper = run(url, acme, state, "modify_scenario", {"value": 6000})
    assert "error" not in cheaper, cheaper
    adj = cheaper["scenario"]["scenarios"][0]["adjustments"][0]
    assert adj["value"] == 6000
    assert adj["start"] == "2026-03"
    assert adj["line"] == "opex"
    assert cheaper["scenarios"][0]["ending_cash"]["p50_money"] == "$1.6M"


def test_bad_arguments_return_an_error_result(env):
    url, acme, _, _ = env
    state = ToolState(uuid.UUID(acme))
    unknown = run(url, acme, state, "not_a_tool", {})
    assert unknown == {"error": "Unknown tool not_a_tool."}

    bad_horizon = run(url, acme, state, "get_numbers", {"horizon": "weekly"})
    assert "error" in bad_horizon
    assert "horizon" in bad_horizon["error"]

    missing_value = run(url, acme, state, "run_scenario", {
        "adjustments": [{"line": "opex", "start": "2026-03"}],
    })
    assert "error" in missing_value

    extra = run(url, acme, state, "get_numbers", {"nope": 1})
    assert "error" in extra

    no_scenario = run(url, acme, state, "modify_scenario", {"start": "2026-03"})
    assert no_scenario["error"].startswith("No current scenario")

    empty_run = run(url, acme, state, "run_scenario", {})
    assert "error" in empty_run

    # A handler exception still comes back as an error dict.
    broken = run(url, acme, state, "get_books_detail", {"month": "2026-13"})
    assert "error" in broken


def test_another_tenants_result_ids_are_not_found(env):
    url, acme, bravo, empty = env
    acme_state = ToolState(uuid.UUID(acme))
    hired = run(url, acme, acme_state, "run_scenario", HIRE)
    assert hired["id"] == "r1"

    bravo_state = ToolState(uuid.UUID(bravo))
    missing = run(url, bravo, bravo_state, "explain_assumptions", {"result_id": "r1"})
    assert missing == {"error": NOT_FOUND}
    compared = run(url, bravo, bravo_state, "compare_scenarios", {"result_ids": ["r1"]})
    assert compared == {"error": NOT_FOUND}

    # The conversation state is bound to its tenant.
    crossed = run(url, bravo, acme_state, "get_numbers", {})
    assert crossed == {"error": NOT_FOUND}

    acme_books = run(url, acme, ToolState(uuid.UUID(acme)), "get_books_detail", {"category": "receivables"})
    empty_books = run(url, empty, ToolState(uuid.UUID(empty)), "get_books_detail", {"category": "receivables"})
    assert acme_books["total"] == pytest.approx(204078.4)
    assert "error" in empty_books
    assert acme_books["total_money"] not in str(empty_books)
