"""One conversation turn: model ↔ tools until a reply, inside the limits.

Default action mode is the structured JSON action (`chat_action`), as Task 0.1
left it until the live spike. Before a reply is sent, every number is checked
against this turn's tool results, and cards are built from those results.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from .answer import cards_from_results
from .client import LLMBadOutput, LLMConfig, LLMError, LLMUnavailable, chat_action, strip_fences
from .prompt import Context, loop_messages
from .tools import ToolState, call_tool, tool_schemas
from .verify import check_reply, clean_suggestions

log = logging.getLogger("forecast_agent")

MAX_TOOL_CALLS = 6
TURN_TIMEOUT_SECONDS = 45.0
MAX_ACTION_ATTEMPTS = 2
CLARIFY = "I didn't quite catch that. What would you like to know about the business?"
LIMIT_REPLY = "I've gone as far as I can on that question. Could you narrow it down?"
TIME_REPLY = "That question took too long. Could you narrow it down?"


def max_tool_calls() -> int:
    return int(os.getenv("TURN_MAX_TOOL_CALLS", str(MAX_TOOL_CALLS)))


def turn_timeout_seconds() -> float:
    return float(os.getenv("TURN_TIMEOUT_SECONDS", str(TURN_TIMEOUT_SECONDS)))


@dataclass
class TurnResult:
    text: str
    tool_calls: list[str] = field(default_factory=list)
    tool_trace: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_results: list[dict] = field(default_factory=list)
    scenario: dict | None = None
    results: dict = field(default_factory=dict)
    suggestions: list[str] = field(default_factory=list)
    cards: list[dict] = field(default_factory=list)

    def reply_json(self) -> dict:
        return {"text": self.text, "cards": self.cards, "suggestions": self.suggestions[:3]}


def restore_state(tenant_id: uuid.UUID, scenario: dict | None, results: dict | None) -> ToolState:
    state = ToolState(tenant_id)
    state.scenario = scenario or None
    state.results = dict(results or {})
    nums = [int(k[1:]) for k in state.results if isinstance(k, str) and k.startswith("r") and k[1:].isdigit()]
    state._n = max(nums) if nums else 0
    if state._n:
        state.current_result_id = f"r{state._n}"
    return state


def parse_action(content: str) -> dict:
    """Return {kind: reply|call|unusable, ...}."""
    try:
        obj = json.loads(strip_fences(content))
    except json.JSONDecodeError as e:
        return {"kind": "unusable", "error": f"not JSON: {e}"}
    if not isinstance(obj, dict):
        return {"kind": "unusable", "error": "action must be a JSON object"}
    action = obj.get("action")
    if action == "reply":
        text = (obj.get("text") or "").strip()
        if not text:
            return {"kind": "unusable", "error": "reply with empty text"}
        return {"kind": "reply", "text": text}
    if action == "call":
        tool = obj.get("tool")
        if not tool or not isinstance(tool, str):
            return {"kind": "unusable", "error": "call with no tool"}
        args = obj.get("args") or {}
        if not isinstance(args, dict):
            return {"kind": "unusable", "error": "args must be an object"}
        return {"kind": "call", "tool": tool, "args": args}
    return {"kind": "unusable", "error": f"unknown action {action!r}"}


def _add_usage(result: TurnResult, prompt_tokens: int | None, completion_tokens: int | None) -> None:
    result.prompt_tokens += prompt_tokens or 0
    result.completion_tokens += completion_tokens or 0


def _finish(result: TurnResult, text: str, state: ToolState) -> TurnResult:
    result.text = text
    result.scenario = state.scenario
    result.results = state.results
    result.cards = cards_from_results(result.tool_results)
    result.suggestions = clean_suggestions(result.suggestions)
    log.info(
        "turn finished tools=%s prompt_tokens=%s completion_tokens=%s",
        result.tool_calls, result.prompt_tokens, result.completion_tokens,
    )
    return result


def _checked_reply(
    result: TurnResult,
    text: str,
    message: str,
    cfg: LLMConfig,
    messages: list[dict],
) -> str:
    def regenerate(bad: list[str]) -> str:
        named = ", ".join(bad)
        retry_messages = messages + [{
            "role": "user",
            "content": (
                f"That reply used numbers that no tool returned: {named}. "
                "Reply again with the corrected JSON object only. "
                "Use only numbers from the tool results or the owner's message."
            ),
        }]
        try:
            chat = chat_action(cfg, retry_messages)
        except LLMBadOutput:
            return ""
        _add_usage(result, chat.prompt_tokens, chat.completion_tokens)
        parsed = parse_action(chat.content)
        if parsed.get("kind") == "reply":
            return parsed["text"]
        return ""

    return check_reply(text, result.tool_results, message, regenerate=regenerate)


def run_turn(
    db: Session,
    tenant_id: uuid.UUID,
    message: str,
    ctx: Context,
    cfg: LLMConfig,
    state: ToolState | None = None,
    history: list[dict] | None = None,
) -> TurnResult:
    """Run one owner message to a reply. Unusable model output becomes a
    clarifying question; it does not fail the turn."""
    state = state or ToolState(tenant_id)
    result = TurnResult(text="")
    messages = loop_messages(ctx, message, history, state.scenario, tool_schemas())
    deadline = time.monotonic() + turn_timeout_seconds()
    limit = max_tool_calls()

    while True:
        if time.monotonic() >= deadline:
            return _finish(result, TIME_REPLY if not result.tool_results else LIMIT_REPLY, state)
        if len(result.tool_calls) >= limit:
            return _finish(result, LIMIT_REPLY, state)

        parsed = None
        last_error = None
        for attempt in range(1, MAX_ACTION_ATTEMPTS + 1):
            try:
                chat = chat_action(cfg, messages)
            except LLMUnavailable:
                raise
            except LLMBadOutput as e:
                last_error = str(e)
                _add_usage(result, None, None)
                messages = messages + [
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": f"That reply can't be used: {last_error}. "
                     "Reply again with the corrected JSON object only."},
                ]
                continue
            except LLMError:
                raise
            _add_usage(result, chat.prompt_tokens, chat.completion_tokens)
            parsed = parse_action(chat.content)
            if parsed["kind"] != "unusable":
                messages = messages + [{"role": "assistant", "content": chat.content}]
                break
            last_error = parsed["error"]
            messages = messages + [
                {"role": "assistant", "content": chat.content},
                {"role": "user", "content": f"That reply can't be used: {last_error}. "
                 "Reply again with the corrected JSON object only."},
            ]
            parsed = None
        if parsed is None:
            return _finish(result, CLARIFY, state)

        if parsed["kind"] == "reply":
            text = _checked_reply(result, parsed["text"], message, cfg, messages)
            return _finish(result, text, state)

        if len(result.tool_calls) >= limit:
            return _finish(result, LIMIT_REPLY, state)

        tool_out = call_tool(db, tenant_id, state, parsed["tool"], parsed["args"])
        result.tool_calls.append(parsed["tool"])
        result.tool_trace.append({"name": parsed["tool"], "args": parsed["args"]})
        result.tool_results.append(tool_out)
        messages.append({
            "role": "user",
            "content": f"TOOL RESULT {parsed['tool']}: {json.dumps(tool_out, default=str)}",
        })
