"""Number check and cards (Task 1.3)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm.answer import cards_from_results, money  # noqa: E402
from llm.verify import FALLBACK, check_reply, extract, mismatches  # noqa: E402

NUMBERS = {
    "id": "r1",
    "kind": "numbers",
    "cash_today": 720708.19,
    "cash_today_money": "$721K",
    "cash": {
        "p10": 899397.19, "p50": 910021.04, "p90": 920151.38,
        "p10_money": "$899K", "p50_money": "$910K", "p90_money": "$920K",
        "label": "Cash at the end of March 2026", "unit": "usd",
    },
    "metrics": [
        {"id": "revenue", "label": "Revenue", "value": 199981.78, "unit": "usd", "money": "$200K"},
        {"id": "grossMargin", "label": "Gross margin", "value": 82.7, "unit": "percent", "percent": "82.7%"},
    ],
    "horizon": "3m",
    "runway_months": 12,
}
BOOKS = {
    "id": "r2",
    "kind": "books",
    "month": "2025-12",
    "account": "Hosting",
    "lines": [{"account": "Hosting", "category": "cogs", "value": 28596.21, "money": "$29K"}],
    "total": 28596.21,
    "total_money": "$29K",
}
SCENARIO = {
    "id": "r3",
    "kind": "scenario",
    "scenarios": [{
        "name": "Hire 2",
        "ending_cash": {
            "p10": 1400000, "p50": 1505351.05, "p90": 1600000,
            "p10_money": "$1.4M", "p50_money": "$1.5M", "p90_money": "$1.6M",
            "label": "Cash at the end of December 2026", "unit": "usd",
        },
        "adjustments": [{"line": "opex", "value": 20000, "start": "2026-03"}],
    }],
    "baseline_ending_cash": {"p50": 1692482.17, "p50_money": "$1.7M", "p10": 1, "p90": 2, "unit": "usd"},
}
COMPARISON = {
    "id": "r4",
    "kind": "comparison",
    "result_ids": ["r3"],
    "rows": [
        {"label": "Hire 2", "value": "$1.5M"},
        {"label": "Baseline", "value": "$1.7M"},
    ],
}


def kinds(text):
    return [(raw, kind, norm) for raw, kind, norm in extract(text)]


def test_extracts_money_percent_count_and_month():
    found = kinds("Cash ends March at $128K (likely $1.7M). Margin 14.2%. 3 invoices. 120k pay.")
    norms = {norm for _, _, norm in found}
    assert "$128K" in norms
    assert "$1.7M" in norms
    assert "14.2%" in norms
    assert "3" in norms
    assert "March" in norms
    assert money(128_000) == "$128K"
    assert money(1_700_000) == "$1.7M"
    # Horizon labels such as 3m are not money.
    assert all(kind != "money" for _, kind, _ in extract("cash in 3m"))


def test_matching_accepts_tool_and_owner_numbers():
    text = "Cash today is $721K. Margin 82.7%. Runway 12 months. You asked about 3 months."
    assert mismatches(text, [NUMBERS], "What's cash in 3 months?") == []
    assert mismatches("Hosting was $29K last December.", [BOOKS], "") == []
    assert mismatches("Hire 2 in March at $20K leaves $1.5M.", [SCENARIO], "hire two engineers") == []


def test_mismatch_is_named():
    bad = mismatches("Cash today is $999K.", [NUMBERS], "How much cash today?")
    assert bad == ["$999K"]


def test_mismatch_regenerates_once_then_falls_back():
    calls = []

    def once(bad):
        calls.append(bad)
        return "Cash today is $721K."

    assert check_reply("Cash today is $999K.", [NUMBERS], "", regenerate=once) == "Cash today is $721K."
    assert calls == [["$999K"]]

    def still_wrong(bad):
        calls.append(bad)
        return "Cash today is $888K."

    calls.clear()
    assert check_reply("Cash today is $999K.", [NUMBERS], "", regenerate=still_wrong) == FALLBACK
    assert len(calls) == 1


def test_cards_come_only_from_tool_results():
    cards = cards_from_results([NUMBERS, BOOKS, SCENARIO, COMPARISON, {"error": "not found"}])
    kinds_found = [c["kind"] for c in cards]
    assert kinds_found == ["metrics", "range", "metrics", "range", "comparison"]
    metrics = cards[0]
    assert metrics["metrics"][0]["id"] == "revenue"
    assert cards[1]["resultId"] == "r1"
    assert cards[1]["range"]["p50"] == 910021.04
    assert cards[3]["resultId"] == "r3"
    assert cards[4]["rows"][0] == {"label": "Hire 2", "value": "$1.5M"}
    # A made-up figure in a reply is not copied onto a card.
    assert all("$999K" not in str(card) for card in cards)
