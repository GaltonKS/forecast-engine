"""Task 0.1 spike script: stand-in model, native tool messages, /query baseline."""
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm.client import LLMConfig  # noqa: E402
from spike_tools import (  # noqa: E402
    SPIKE_TURNS,
    baseline_fake_transport,
    fake_transport,
    native_tools,
    run_turn,
    score_query_baseline,
)


def test_native_tools_use_engine_argument_names():
    by_name = {t["function"]["name"]: t["function"]["parameters"] for t in native_tools()}
    assert "result_ids" in by_name["compare_scenarios"]["properties"]
    assert "result_id" in by_name["explain_assumptions"]["properties"]
    assert "resultIds" not in by_name["compare_scenarios"]["properties"]


def test_fake_spike_matches_every_turn():
    cfg = LLMConfig(base_url="http://fake/v1", model="fake", transport=fake_transport(), guided="json_schema")
    for mode in ("native", "structured"):
        for turn in SPIKE_TURNS:
            result = run_turn(cfg, mode, turn, "system")
            assert result["matched"], result


def test_native_parallel_tool_calls_share_one_assistant_message():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["messages"])
        if len(seen) == 1:
            return httpx.Response(200, json={
                "choices": [{"message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_a", "type": "function",
                         "function": {"name": "get_numbers", "arguments": "{}"}},
                        {"id": "call_b", "type": "function",
                         "function": {"name": "run_scenario", "arguments": "{}"}},
                    ],
                }, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            })
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "Cash is covered and the hire is in."},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8},
        })

    cfg = LLMConfig(base_url="http://fake/v1", model="fake", transport=httpx.MockTransport(handler))
    turn = next(t for t in SPIKE_TURNS if t["id"] == "two-questions")
    result = run_turn(cfg, "native", turn, "system")
    assert result["matched"], result
    follow_up = seen[1]
    assistant = [m for m in follow_up if m["role"] == "assistant"]
    tools = [m for m in follow_up if m["role"] == "tool"]
    assert len(assistant) == 1
    assert [c["id"] for c in assistant[0]["tool_calls"]] == ["call_a", "call_b"]
    assert [m["tool_call_id"] for m in tools] == ["call_a", "call_b"]


def test_structured_retries_one_unusable_reply():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        content = "not json" if calls["n"] == 1 else json.dumps({
            "action": "reply", "text": "Yes, I'm here.", "tool": None, "args": None,
        })
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

    cfg = LLMConfig(base_url="http://fake/v1", model="fake", transport=httpx.MockTransport(handler),
                    guided="json_schema")
    turn = next(t for t in SPIKE_TURNS if t["id"] == "greeting")
    result = run_turn(cfg, "structured", turn, "system")
    assert result["matched"], result
    assert calls["n"] == 2


def test_fake_baseline_scores_every_first_turn():
    cfg = LLMConfig(base_url="http://fake/v1", model="fake", transport=baseline_fake_transport(),
                    guided="json_schema")
    rows = score_query_baseline(cfg)
    failed = [r["id"] for r in rows if not r["passed"]]
    assert failed == [], rows
    assert len(rows) == 16
