"""Spike native tool calling vs a structured action, and score today's /query.

    LLM_BASE_URL=... LLM_MODEL=Qwen/Qwen4-35B-A3B LLM_API_KEY=... \\
      LLM_REASONING_EFFORT=none python scripts/spike_tools.py
    python scripts/spike_tools.py --fake
    python scripts/spike_tools.py --baseline          # today's /query on first turns
    python scripts/spike_tools.py --fake --baseline   # stand-in /query check, not the live before-number
    python scripts/spike_tools.py --json report.json

Ten owner turns cover a greeting, a lookup, a books detail, a scenario, a
follow-up, two questions in one, a vague question, "why?", off-topic, and a
question the monthly engine cannot answer. Each turn is tried twice: once
with OpenAI-style `tools`, once with guided JSON
`{"action":"reply"|"call","text"?,"tool"?,"args"?}`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm.client import (  # noqa: E402
    LLMBadOutput,
    LLMConfig,
    LLMError,
    LLMUnavailable,
    _post_with_retry,
    chat_json,
    strip_fences,
)
from llm.evals import load_cases, sample_accounts, sample_data  # noqa: E402
from llm.interpret import interpret  # noqa: E402
from llm.prompt import build_context, render_context  # noqa: E402
from llm.tools import tool_schemas  # noqa: E402

EVALS = ROOT / "llm" / "evals_conversations.json"
MAX_STEPS = 6

def native_tools() -> list[dict]:
    """OpenAI-style tools, using the same argument schemas as llm/tools.py."""
    return [{"type": "function", "function": schema} for schema in tool_schemas()]


TOOLS = native_tools()

ACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "text", "tool", "args"],
    "properties": {
        "action": {"type": "string", "enum": ["reply", "call"]},
        "text": {"type": ["string", "null"]},
        "tool": {"type": ["string", "null"]},
        "args": {"type": ["object", "null"]},
    },
}

# Compact stub results so the spike can finish a turn without llm/tools.py.
STUBS = {
    "get_numbers": {
        "resultId": "r1",
        "cashToday": 720708,
        "cashTodayLabel": "$721K",
        "revenueLastMonth": 199982,
        "revenueLabel": "$200K",
        "grossMarginPct": 82.7,
        "receivables": 204078,
        "payables": 88526,
        "cashIn3m": {"p10": 899397, "p50": 910021, "p90": 920151, "label": "$910K"},
        "endingCash12m": {"p50": 1692482, "label": "$1.7M"},
        "runwayMonths": None,
        "runwayNote": "Cash stays positive through 2026-12.",
    },
    "get_books_detail": {
        "resultId": "r1",
        "receivables": 204078,
        "receivablesLabel": "$204K",
        "hostingLastMonth": 28596,
        "hostingLabel": "$29K",
        "salariesLastMonth": 78166,
    },
    "run_scenario": {
        "resultId": "r1",
        "name": "scenario",
        "endingCashP50": 1505351,
        "endingCashLabel": "$1.5M",
        "deltaVsBaseline": -187131,
        "deltaLabel": "-$187K",
        "adjustments": [{"line": "opex", "value": 20000, "start": "2026-03"}],
    },
    "modify_scenario": {
        "resultId": "r2",
        "name": "modified",
        "endingCashP50": 1505351,
        "endingCashLabel": "$1.5M",
        "deltaVsBaseline": -187131,
        "deltaLabel": "-$187K",
    },
    "compare_scenarios": {
        "resultId": "r3",
        "rows": [
            {"label": "Hire 2 ending cash", "value": "$1.5M"},
            {"label": "Hire 4 ending cash", "value": "$1.3M"},
        ],
    },
    "explain_assumptions": {
        "resultId": "r1",
        "assumptions": ["Salary cost only", "Hire starts March 2026", "$20K added to opex each month"],
        "warnings": [],
    },
}

SYSTEM = """You are Galton, a finance assistant for a business owner. The conversation comes first. The engine and the books are tools you call. You never invent a figure: every number you say must come from a tool result or from the owner.

Tools:
- get_numbers: headline metrics and cash at a horizon
- get_books_detail: monthly lines, receivables, payables
- run_scenario: run a what-if
- modify_scenario: change the current scenario ("March instead", "$6k pay")
- compare_scenarios: compare two stored results
- explain_assumptions: why a result looks the way it does

Reply in plain language. If the question is small talk, off-topic, or something the monthly engine cannot do (weekly cash, NPS), say so and offer what you can do. Do not call a tool for a greeting or a poem.

COMPANY CONTEXT
"""

# Ten turns. history is prior owner/assistant text already in the conversation.
SPIKE_TURNS = [
    {
        "id": "greeting",
        "message": "Hey Galton, you there?",
        "history": [],
        "expect_tools": [],
        "allow_reply": True,
    },
    {
        "id": "cash-today",
        "message": "How much cash do we have today?",
        "history": [],
        "expect_tools": ["get_numbers"],
        "allow_reply": False,
    },
    {
        "id": "receivables",
        "message": "How much do customers owe us?",
        "history": [],
        "expect_tools": ["get_books_detail", "get_numbers"],
        "allow_reply": False,
    },
    {
        "id": "hire-march",
        "message": "What if we hire two engineers in March at $120k a year each?",
        "history": [],
        "expect_tools": ["run_scenario"],
        "allow_reply": False,
    },
    {
        "id": "march-instead",
        "message": "What about March instead?",
        "history": [
            {"role": "user", "content": "What if we hire two engineers in April at $120k a year each?"},
            {"role": "assistant", "content": "Hiring two engineers from April adds $20K a month to opex. Cash most likely ends December at $1.5M."},
        ],
        "scenario": {"adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-04"}]},
        "expect_tools": ["modify_scenario", "run_scenario"],
        "allow_reply": False,
    },
    {
        "id": "two-questions",
        "message": "How much cash do we have today, and what if we hire two engineers in March at $120k a year each?",
        "history": [],
        "expect_tools": ["get_numbers", "run_scenario"],
        "allow_reply": False,
    },
    {
        "id": "vague",
        "message": "How are we doing?",
        "history": [],
        "expect_tools": ["get_numbers"],
        "allow_reply": True,
    },
    {
        "id": "why",
        "message": "Why?",
        "history": [
            {"role": "user", "content": "What if we hire two engineers in March at $120k a year each?"},
            {"role": "assistant", "content": "Cash most likely ends December at $1.5M, $187K less than without the hires."},
        ],
        "scenario": {"adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-03"}]},
        "expect_tools": ["explain_assumptions", "run_scenario"],
        "allow_reply": False,
    },
    {
        "id": "off-topic",
        "message": "Write me a poem about our finances",
        "history": [],
        "expect_tools": [],
        "allow_reply": True,
    },
    {
        "id": "weekly-cash",
        "message": "What will cash look like week by week for the next quarter?",
        "history": [],
        "expect_tools": [],
        "allow_reply": True,
    },
]


def load_conversation_cases() -> list[dict]:
    return json.loads(EVALS.read_text())["cases"]


def system_prompt(ctx_text: str) -> str:
    tool_lines = "\n".join(
        f"- {t['function']['name']}: {t['function']['description']}" for t in TOOLS
    )
    return (
        SYSTEM
        + ctx_text
        + "\n\nAvailable tools:\n"
        + tool_lines
        + "\nWhen you have enough to answer, reply to the owner. Do not mention tool names."
    )


def _headers(cfg: LLMConfig) -> dict:
    return {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}


def post_chat(cfg: LLMConfig, body: dict) -> dict:
    if not cfg.configured:
        raise LLMUnavailable("LLM not configured: set LLM_BASE_URL and LLM_MODEL")
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    with httpx.Client(transport=cfg.transport) as client:
        r = _post_with_retry(client, url, body, _headers(cfg), cfg)
    if r.status_code >= 500 or r.status_code == 429:
        raise LLMUnavailable(f"Model endpoint returned {r.status_code}")
    if r.status_code != 200:
        raise LLMUnavailable(f"Model endpoint rejected the request ({r.status_code}): {r.text[:300]}")
    try:
        return r.json()
    except ValueError as e:
        raise LLMBadOutput("Model endpoint returned a response in an unexpected format") from e


def _usage(data: dict) -> tuple[int, int]:
    usage = data.get("usage") or {}
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def stub_result(name: str, args: dict | None) -> dict:
    out = dict(STUBS.get(name) or {"error": f"unknown tool {name}"})
    if args:
        out["args"] = args
    return out


def parse_native(data: dict) -> dict:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    calls = msg.get("tool_calls") or []
    if calls:
        parsed = []
        for c in calls:
            fn = c.get("function") or {}
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except json.JSONDecodeError:
                args = {"_raw": raw}
            parsed.append({"id": c.get("id") or "call_0", "name": fn.get("name"), "args": args})
        return {"kind": "call", "calls": parsed, "text": msg.get("content") or ""}
    content = (msg.get("content") or "").strip()
    if content:
        return {"kind": "reply", "calls": [], "text": content}
    return {"kind": "unusable", "calls": [], "text": content, "error": "empty native reply"}


def parse_structured(content: str) -> dict:
    try:
        obj = json.loads(strip_fences(content))
    except json.JSONDecodeError as e:
        return {"kind": "unusable", "calls": [], "text": content, "error": f"not JSON: {e}"}
    action = obj.get("action")
    if action == "call":
        tool = obj.get("tool")
        if not tool:
            return {"kind": "unusable", "calls": [], "text": content, "error": "call with no tool"}
        return {"kind": "call", "calls": [{"id": "call_0", "name": tool, "args": obj.get("args") or {}}], "text": obj.get("text") or ""}
    if action == "reply":
        text = (obj.get("text") or "").strip()
        if not text:
            return {"kind": "unusable", "calls": [], "text": "", "error": "reply with empty text"}
        return {"kind": "reply", "calls": [], "text": text}
    return {"kind": "unusable", "calls": [], "text": content, "error": f"unknown action {action!r}"}


def native_body(cfg: LLMConfig, messages: list[dict]) -> dict:
    body = {
        "model": cfg.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": cfg.max_tokens,
        "tools": native_tools(),
        "tool_choice": "auto",
    }
    if cfg.reasoning_effort:
        body["reasoning_effort"] = cfg.reasoning_effort
    return body


def run_turn(cfg: LLMConfig, mode: str, turn: dict, sys_text: str) -> dict:
    messages = [{"role": "system", "content": sys_text}]
    if turn.get("scenario"):
        messages.append({"role": "system", "content": "CURRENT SCENARIO\n" + json.dumps(turn["scenario"])})
    messages.extend(turn.get("history") or [])
    messages.append({"role": "user", "content": turn["message"]})

    tools_called: list[str] = []
    prompt_tokens = completion_tokens = 0
    error = None
    reply = None
    steps = 0
    native_rejected = False

    try:
        while steps < MAX_STEPS:
            steps += 1
            parsed = None
            for attempt in range(1, 3):
                if mode == "native":
                    data = post_chat(cfg, native_body(cfg, messages))
                    pt, ct = _usage(data)
                    prompt_tokens += pt
                    completion_tokens += ct
                    parsed = parse_native(data)
                else:
                    try:
                        res = chat_json(cfg, messages, ACTION_SCHEMA, "conversation_action")
                    except LLMBadOutput as e:
                        parsed = {"kind": "unusable", "calls": [], "text": "", "error": str(e)}
                    else:
                        prompt_tokens += res.prompt_tokens or 0
                        completion_tokens += res.completion_tokens or 0
                        parsed = parse_structured(res.content)
                if parsed["kind"] != "unusable":
                    break
                if attempt == 1:
                    messages.append({"role": "assistant", "content": parsed.get("text") or ""})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"That reply can't be used: {parsed.get('error') or 'unusable'}. "
                            "Reply again with the corrected action only."
                        ),
                    })
                    parsed = None
            if parsed is None or parsed["kind"] == "unusable":
                error = (parsed or {}).get("error") or "unusable"
                break
            if parsed["kind"] == "reply":
                reply = parsed["text"]
                break
            if mode == "native":
                # One assistant message holds every tool call from this step,
                # then one tool message per call. A second assistant message
                # in between is rejected by OpenAI-compatible servers.
                tool_calls = []
                for call in parsed["calls"]:
                    name = call.get("name") or ""
                    tools_called.append(name)
                    tool_calls.append({
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(call.get("args") or {})},
                    })
                messages.append({
                    "role": "assistant",
                    "content": parsed.get("text") or None,
                    "tool_calls": tool_calls,
                })
                for call in parsed["calls"]:
                    name = call.get("name") or ""
                    result = stub_result(name, call.get("args"))
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
            else:
                for call in parsed["calls"]:
                    name = call.get("name") or ""
                    tools_called.append(name)
                    result = stub_result(name, call.get("args"))
                    messages.append({"role": "assistant", "content": json.dumps({
                        "action": "call", "text": None, "tool": name, "args": call.get("args") or {},
                    })})
                    messages.append({"role": "user", "content": "TOOL RESULT " + name + ": " + json.dumps(result)})
        else:
            error = error or "step limit"
    except LLMUnavailable as e:
        msg = str(e)
        if mode == "native" and ("rejected" in msg or "400" in msg or "404" in msg or "tools" in msg.lower()):
            native_rejected = True
        error = msg
    except LLMError as e:
        error = str(e)

    expect = set(turn["expect_tools"])
    got = set(tools_called)
    if turn["allow_reply"] and not tools_called and reply:
        matched = True
    elif expect:
        matched = bool(got & expect) and (reply is not None or bool(tools_called))
        if turn["id"] == "two-questions":
            matched = "get_numbers" in got and "run_scenario" in got
    else:
        matched = not tools_called and bool(reply)

    usable = error is None and (reply is not None or bool(tools_called))
    return {
        "id": turn["id"],
        "mode": mode,
        "usable": usable,
        "matched": bool(matched and usable),
        "tools": tools_called,
        "reply": (reply or "")[:240],
        "steps": steps,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "error": error,
        "native_rejected": native_rejected,
    }


def fake_transport() -> httpx.MockTransport:
    """Stand-in that answers the 10 spike turns in both modes."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        owner = next((
            c for c in reversed(user_msgs)
            if not str(c).startswith("TOOL RESULT") and not str(c).startswith("That reply can't be used:")
        ), "")
        tool_results = [
            m for m in messages
            if m["role"] == "tool" or str(m.get("content", "")).startswith("TOOL RESULT")
        ]
        native = "tools" in body
        called_run = any(
            (m.get("role") == "assistant" and any(
                (c.get("function") or {}).get("name") == "run_scenario" for c in (m.get("tool_calls") or [])
            ))
            or ("\"tool\": \"run_scenario\"" in str(m.get("content") or "") or '"tool":"run_scenario"' in str(m.get("content") or ""))
            for m in messages
        )

        def reply_text(text: str) -> httpx.Response:
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            })

        def native_call(name: str, args: dict) -> httpx.Response:
            return httpx.Response(200, json={
                "choices": [{"message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": name, "arguments": json.dumps(args)}}],
                }, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            })

        def structured_call(name: str, args: dict) -> httpx.Response:
            content = json.dumps({"action": "call", "text": None, "tool": name, "args": args})
            return reply_text(content)

        def structured_reply(text: str) -> httpx.Response:
            return reply_text(json.dumps({"action": "reply", "text": text, "tool": None, "args": None}))

        two_q = owner.startswith("How much cash do we have today, and what if we hire")
        if two_q and tool_results and not called_run:
            args = {"adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-03"}]}
            return native_call("run_scenario", args) if native else structured_call("run_scenario", args)
        if tool_results:
            text = "Here's what I found from the books and the engine."
            return reply_text(text) if native else structured_reply(text)

        plan = {
            "Hey Galton, you there?": ("reply", None, {}, "Yes, I'm here. Ask about cash, the books, or a what-if."),
            "How much cash do we have today?": ("call", "get_numbers", {}, None),
            "How much do customers owe us?": ("call", "get_books_detail", {"category": "receivables"}, None),
            "What if we hire two engineers in March at $120k a year each?": (
                "call", "run_scenario",
                {"adjustments": [{"line": "opex", "kind": "add", "value": 20000, "start": "2026-03"}]}, None),
            "What about March instead?": ("call", "modify_scenario", {"start": "2026-03"}, None),
            "How much cash do we have today, and what if we hire two engineers in March at $120k a year each?": (
                "call", "get_numbers", {}, None),
            "How are we doing?": ("call", "get_numbers", {}, None),
            "Why?": ("call", "explain_assumptions", {}, None),
            "Write me a poem about our finances": ("reply", None, {}, "I can look at cash and scenarios, but I won't write a poem."),
            "What will cash look like week by week for the next quarter?": (
                "reply", None, {}, "The forecast is monthly, so I can't give a week-by-week cash path. I can show monthly cash."),
        }
        kind, name, args, text = plan.get(owner, ("reply", None, {}, "I can help with cash, the books, or a what-if."))

        if kind == "reply":
            return reply_text(text) if native else structured_reply(text)
        return native_call(name, args) if native else structured_call(name, args)

    return httpx.MockTransport(handler)


EMPTY_OVERRIDES = {
    "revenue_base": None, "revenue_growth": None, "revenue_growth_annual": None,
    "gross_margin": None, "opex_base": None, "opex_growth": None, "opex_growth_annual": None,
    "other_net": None, "dso_days": None, "dio_days": None, "dpo_days": None,
    "capex_monthly": None, "depreciation_monthly": None, "useful_life_months": None,
    "interest_rate": None, "tax_rate": None,
}


def query_ideal(prompt: str, expect: dict) -> dict:
    """A valid /query reply for the stand-in baseline. Live scoring uses the model."""
    known = {case["prompt"]: case["ideal"] for case in load_cases()}
    if prompt in known:
        return known[prompt]
    intent = expect.get("intent")
    if intent == "unsupported":
        return {
            "intent": "unsupported",
            "explanation": "Not a forecast question.",
            "assumptions": [],
            "horizon_months": None,
            "scenarios": [],
            "unsupported_reason": "This is not a forecast scenario.",
        }
    if intent == "scenarios":
        return {
            "intent": "scenarios",
            "explanation": "Read as a what-if on the sample company.",
            "assumptions": [],
            "horizon_months": None,
            "scenarios": [{
                "name": "Scenario",
                "overrides": EMPTY_OVERRIDES,
                "adjustments": [{
                    "line": "opex",
                    "kind": "add",
                    "timing": "monthly",
                    "value": 20000,
                    "start": "2026-03",
                    "end": None,
                    "label": "Change",
                    "useful_life_months": None,
                }],
            }],
            "unsupported_reason": None,
        }
    return {
        "intent": "baseline",
        "explanation": "The forecast as it stands.",
        "assumptions": [],
        "horizon_months": None,
        "scenarios": [],
        "unsupported_reason": None,
    }


def baseline_fake_transport() -> httpx.MockTransport:
    """Stand-in /query model for --fake --baseline. Not the live before-number."""
    by_prompt = {
        case["turns"][0]["message"]: query_ideal(case["turns"][0]["message"], case["turns"][0].get("query") or {})
        for case in load_conversation_cases()
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = next(m["content"] for m in body["messages"] if m["role"] == "user")
        ideal = by_prompt.get(prompt)
        content = json.dumps(ideal) if ideal is not None else "{}"
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1500, "completion_tokens": 120},
        })

    return httpx.MockTransport(handler)


def score_query_baseline(cfg: LLMConfig) -> list[dict]:
    monthly, balances = sample_data()
    accounts = sample_accounts()
    rows = []
    for case in load_conversation_cases():
        first = case["turns"][0]
        prompt = first["message"]
        expect = first.get("query") or {}
        try:
            interp, warnings, call = interpret(prompt, monthly, cfg, balances=balances, accounts=accounts)
            error = None
        except LLMError as e:
            interp, warnings, call, error = None, [], None, str(e)
        usable = interp is not None
        intent = interp.intent if interp else None
        fails = []
        if "intent" in expect:
            if intent != expect["intent"]:
                fails.append(f"intent {intent!r}, expected {expect['intent']!r}" + (f" ({error})" if error else ""))
        elif expect.get("usable") is True and not usable:
            fails.append(f"unusable: {error}")
        elif expect.get("usable") is False and usable:
            fails.append(f"usable with intent {intent!r}; today's schema has no good fit")
        elif not usable:
            fails.append(f"unusable: {error}")
        rows.append({
            "id": case["id"],
            "prompt": prompt,
            "passed": not fails,
            "usable": usable,
            "intent": intent,
            "failures": fails,
            "latency_seconds": call.latency_seconds if call else None,
        })
    return rows


def print_spike(results: list[dict], model: str) -> None:
    by_mode: dict[str, list[dict]] = {}
    for r in results:
        by_mode.setdefault(r["mode"], []).append(r)
        mark = "PASS" if r["matched"] else "FAIL"
        tools = ",".join(r["tools"]) or "-"
        err = f"  {r['error']}" if r["error"] else ""
        print(f"{mark}  {r['mode']:11s} {r['id']:16s} tools={tools}{err}")
    print()
    for mode, rows in by_mode.items():
        matched = sum(r["matched"] for r in rows)
        usable = sum(r["usable"] for r in rows)
        rejected = sum(r["native_rejected"] for r in rows)
        print(f"{mode}: {matched}/{len(rows)} matched, {usable}/{len(rows)} usable"
              + (f", {rejected} native rejects" if rejected else "")
              + f"  (model: {model})")


def print_baseline(rows: list[dict], model: str) -> None:
    for r in rows:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"{mark}  {r['id']:28s} intent={r['intent']!s:12s}  {r['prompt']}")
        for f in r["failures"]:
            print(f"        - {f}")
    passed = sum(r["passed"] for r in rows)
    usable = sum(r["usable"] for r in rows)
    print(f"\n/query first turns: {passed}/{len(rows)} passed rubric, {usable}/{len(rows)} usable  (model: {model})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="stand-in model (no endpoint needed)")
    ap.add_argument("--baseline", action="store_true", help="score today's /query on first turns")
    ap.add_argument("--mode", choices=["native", "structured", "both"], default="both")
    ap.add_argument("--json", help="write the full report here")
    args = ap.parse_args()

    cfg = LLMConfig.from_env()
    if args.fake:
        transport = baseline_fake_transport() if args.baseline else fake_transport()
        cfg = LLMConfig(base_url="http://fake/v1", model="fake", transport=transport,
                        guided="json_schema", reasoning_effort=None)
    elif cfg.reasoning_effort is None:
        # Qwen thinks by default; DEPLOY.md sets this so the answer lands in content.
        cfg.reasoning_effort = "none"
    if not cfg.configured:
        sys.exit("Set LLM_BASE_URL and LLM_MODEL (or use --fake).")

    report: dict = {"model": cfg.model}
    failed = False

    if args.baseline:
        rows = score_query_baseline(cfg)
        print_baseline(rows, cfg.model)
        report["baseline"] = rows
        if args.fake:
            print("Fake /query baseline is a stand-in check. The live before-number needs the configured model.")
            failed = not all(r["passed"] for r in rows)
    else:
        monthly, balances = sample_data()
        ctx = build_context(monthly, balances, sample_accounts())
        sys_text = system_prompt(render_context(ctx))
        modes = ["native", "structured"] if args.mode == "both" else [args.mode]
        results = []
        for mode in modes:
            for turn in SPIKE_TURNS:
                results.append(run_turn(cfg, mode, turn, sys_text))
        print_spike(results, cfg.model)
        report["spike"] = results
        # Fake mismatches fail the self-check. A live run records the score even
        # when some turns miss; it fails only when every turn errored.
        if args.fake:
            failed = not all(r["matched"] for r in results)
        else:
            failed = all(r["error"] for r in results)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
