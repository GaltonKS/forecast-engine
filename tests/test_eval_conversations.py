"""Conversation evals (Task 2.1)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_conversations import FakeClient, load_cases, run_eval, score_turn, tools_ok  # noqa: E402


def test_score_turn_flags_tools_numbers_and_banned_phrases():
    turn = {
        "message": "How much cash do we have today?",
        "expect": {
            "tools": [{"name": "get_numbers", "args": {}}],
            "numbers": ["$721K"],
            "must_not": ["Traceback"],
        },
    }
    assert score_turn(turn, "Cash today is $721K.", [{"name": "get_numbers", "args": {}}], "done") == []
    fails = score_turn(turn, "Cash today is $999K. Traceback", [{"name": "run_scenario", "args": {}}], "done")
    assert any("tools" in f for f in fails)
    assert any("numbers" in f for f in fails)
    assert any("banned" in f for f in fails)
    assert tools_ok(
        [{"name": "run_scenario", "args": {"adjustments": [{"line": "opex", "value": 20000, "start": "2026-04"}]}}],
        [{"name": "run_scenario", "args": {"adjustments": [{"line": "opex", "start": "2026-04"}]}}],
    )


def test_fake_eval_scores_every_case():
    client = FakeClient()
    try:
        report = run_eval(client)
    finally:
        client.close()
    assert report["total"] == len(load_cases())
    failed = [case["id"] for case in report["cases"] if not case["passed"]]
    assert failed == [], report
    assert report["avg_tool_calls"] >= 0
    assert report["avg_tokens"] > 0
