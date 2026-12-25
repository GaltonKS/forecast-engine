"""Score conversation evals against C1 to C3.

    python scripts/eval_conversations.py --fake
    python scripts/eval_conversations.py --base-url https://forecast.example --api-key ...
    python scripts/eval_conversations.py --fake --only hire-then-march-instead --json report.json

Each turn is scored on expected tool calls (name + key args), numbers the
reply may contain, and banned phrases. The command prints pass rate per case
and overall, plus average tool calls and tokens per turn.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm.client import LLMConfig  # noqa: E402
from llm.verify import extract, normalize  # noqa: E402

EVALS = ROOT / "llm" / "evals_conversations.json"
SAMPLE = ROOT / "sample_data" / "sample_financials.csv"
BALANCES = ROOT / "sample_data" / "sample_balances.csv"
ADMIN = "eval-admin"
POLL_SECONDS = 60


def load_cases() -> list[dict]:
    return json.loads(EVALS.read_text())["cases"]


def _allowed_numbers(expect: dict, owner: str) -> set[str]:
    allowed: set[str] = set()
    for item in list(expect.get("numbers") or []) + [owner]:
        text = str(item)
        allowed.add(text.strip())
        allowed.add(text.strip().lower())
        for raw, kind, norm in extract(text):
            allowed.add(raw.strip())
            allowed.add(norm)
            allowed.add(norm.lower())
        if text and not extract(text):
            # Bare tokens such as 120k or 720708.
            kind = "money" if any(ch in text for ch in "$KkMm") else "count"
            if text.endswith("%"):
                kind = "percent"
            allowed.add(normalize(text, kind))
    return allowed


def numbers_ok(reply: str, expect: dict, owner: str) -> list[str]:
    allowed = _allowed_numbers(expect, owner)
    bad = []
    for raw, kind, norm in extract(reply or ""):
        candidates = {raw.strip(), raw.strip().lower(), norm, norm.lower()}
        if candidates.isdisjoint(allowed):
            bad.append(raw.strip())
    return bad


def _subset(expected, actual) -> bool:
    if isinstance(expected, dict):
        if isinstance(actual, dict) and all(k in actual and _subset(v, actual[k]) for k, v in expected.items()):
            return True
        if isinstance(actual, dict):
            return any(_subset(expected, v) for v in actual.values())
        if isinstance(actual, list):
            return any(_subset(expected, v) for v in actual)
        return False
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        return all(any(_subset(item, candidate) for candidate in actual) for item in expected)
    if isinstance(expected, (int, float)) or isinstance(actual, (int, float)):
        try:
            return float(expected) == float(actual)
        except (TypeError, ValueError):
            return expected == actual
    return expected == actual


def tools_ok(actual: list[dict], expected: list[dict]) -> bool:
    if not expected:
        return not actual
    i = 0
    for call in actual:
        want = expected[i]
        if call.get("name") == want.get("name") and _subset(want.get("args") or {}, call.get("args") or {}):
            i += 1
            if i == len(expected):
                return True
    return False


def score_turn(turn: dict, reply: str, tool_trace: list[dict], status: str) -> list[str]:
    expect = turn["expect"]
    fails = []
    if status != "done":
        fails.append(f"status {status}")
        return fails
    if not tools_ok(tool_trace, expect.get("tools") or []):
        got = [c.get("name") for c in tool_trace]
        want = [c.get("name") for c in (expect.get("tools") or [])]
        fails.append(f"tools {got}, expected {want}")
    bad_numbers = numbers_ok(reply, expect, turn["message"])
    if bad_numbers:
        fails.append("numbers not allowed: " + ", ".join(bad_numbers))
    for phrase in expect.get("must_not") or []:
        if phrase and phrase.lower() in (reply or "").lower():
            fails.append(f"banned phrase {phrase!r}")
    return fails


def fake_transport() -> httpx.MockTransport:
    """Stand-in that follows the eval cases: expected tools, then allowed numbers."""
    by_message = {}
    for case in load_cases():
        for turn in case["turns"]:
            by_message[turn["message"]] = turn

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        owner = next((c for c in reversed(user_msgs) if not str(c).startswith("TOOL RESULT")), "")
        tool_results = [str(m.get("content") or "") for m in messages if str(m.get("content") or "").startswith("TOOL RESULT")]
        turn = by_message.get(owner) or {"message": owner, "expect": {"tools": [], "numbers": [], "must_not": []}}
        expect = turn["expect"]
        tools = expect.get("tools") or []

        def reply_json(payload: dict) -> httpx.Response:
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            })

        if len(tool_results) < len(tools):
            step = tools[len(tool_results)]
            args = dict(step.get("args") or {})
            if step["name"] == "run_scenario" and "adjustments" in args:
                args["adjustments"] = [
                    {"kind": "add", "timing": "monthly", **adj} for adj in args["adjustments"]
                ]
            return reply_json({"action": "call", "text": None, "tool": step["name"], "args": args})

        blob = " ".join(tool_results) + " " + owner
        allowed_from_tools = set()
        for raw, kind, norm in extract(blob):
            allowed_from_tools.update({raw.strip(), raw.strip().lower(), norm, norm.lower()})
        usable = []
        for item in expect.get("numbers") or []:
            token = str(item)
            norms = {token, token.lower()}
            for raw, kind, norm in extract(token):
                norms.update({raw.strip(), norm, norm.lower()})
            if norms & allowed_from_tools or token.lower() in owner.lower():
                usable.append(token)
        text = "Here's what I found."
        if usable:
            text = "From the latest figures: " + ", ".join(usable[:6]) + "."
        elif not tools:
            text = "I can help with cash, the books, or a what-if."
        return reply_json({"action": "reply", "text": text, "tool": None, "args": None})

    return httpx.MockTransport(handler)


class FakeClient:
    def __init__(self):
        from fastapi.testclient import TestClient

        from app.config import Settings
        from app.main import create_app
        import app.jobs as jobs_mod

        self._jobs_mod = jobs_mod
        self._orig = jobs_mod.llm_config
        jobs_mod.llm_config = lambda: LLMConfig(
            base_url="http://fake/v1", model="fake", transport=fake_transport(), timeout_seconds=5,
        )
        self._tmpdir = tempfile.TemporaryDirectory()
        url = f"sqlite:///{self._tmpdir.name}/eval.db"
        self._cm = TestClient(create_app(Settings(database_url=url, api_key=ADMIN, cors_origins=[])))
        self.client = self._cm.__enter__()
        self.headers = {"Authorization": f"Bearer {ADMIN}"}

    def close(self):
        self._cm.__exit__(None, None, None)
        self._jobs_mod.llm_config = self._orig
        self._tmpdir.cleanup()

    def post(self, path, **kw):
        return self.client.post(path, headers=self.headers, **kw)

    def get(self, path):
        return self.client.get(path, headers=self.headers)


class LiveClient:
    def __init__(self, base_url: str, api_key: str):
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=60)
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def close(self):
        self.client.close()

    def post(self, path, **kw):
        return self.client.post(path, headers=self.headers, **kw)

    def get(self, path):
        return self.client.get(path, headers=self.headers)


def _prepare(client) -> str:
    tenant = client.post("/tenants", json={"name": "Eval Co"}).json()["id"]
    for path in (SAMPLE, BALANCES):
        r = client.post(
            f"/tenants/{tenant}/actuals/upload",
            files={"file": (path.name, path.read_bytes(), "text/csv")},
        )
        if r.status_code != 200:
            raise RuntimeError(f"upload failed: {r.status_code} {r.text}")
    return tenant


def _poll(client, tenant: str, cid: str, turn_id: str) -> dict:
    deadline = time.monotonic() + POLL_SECONDS
    last = {}
    while time.monotonic() < deadline:
        last = client.get(f"/tenants/{tenant}/conversations/{cid}/turns/{turn_id}").json()
        if last.get("status") in ("done", "failed"):
            return last
        time.sleep(0.2)
    return last


def run_case(client, tenant: str, case: dict) -> dict:
    started = client.post(f"/tenants/{tenant}/conversations")
    if started.status_code != 200:
        return {"id": case["id"], "passed": False, "turns": [], "failures": [f"start {started.status_code}"]}
    cid = started.json()["id"]
    history = []
    turn_rows = []
    failures = []
    for i, turn in enumerate(case["turns"], start=1):
        posted = client.post(
            f"/tenants/{tenant}/conversations/{cid}/turns",
            json={"message": turn["message"], "history": history[-12:]},
        )
        if posted.status_code != 202:
            failures.append(f"turn {i}: post {posted.status_code}")
            turn_rows.append({"passed": False, "tool_calls": 0, "tokens": 0})
            break
        turn_id = posted.json()["id"]
        done = _poll(client, tenant, cid, turn_id)
        job = client.get(f"/tenants/{tenant}/jobs/{turn_id}")
        payload = job.json().get("result") or {} if job.status_code == 200 else {}
        reply = ((done.get("reply") or {}).get("text")) or done.get("error") or ""
        trace = payload.get("tool_trace") or [{"name": n, "args": {}} for n in (payload.get("tool_calls") or [])]
        fails = score_turn(turn, reply, trace, done.get("status") or "failed")
        tokens = (payload.get("prompt_tokens") or 0) + (payload.get("completion_tokens") or 0)
        turn_rows.append({
            "passed": not fails,
            "tool_calls": len(payload.get("tool_calls") or []),
            "tokens": tokens,
            "failures": fails,
            "reply": reply,
        })
        for fail in fails:
            failures.append(f"turn {i}: {fail}")
        history.append({"role": "user", "text": turn["message"]})
        if reply:
            history.append({"role": "assistant", "text": reply})
    passed_turns = sum(1 for row in turn_rows if row["passed"])
    return {
        "id": case["id"],
        "passed": not failures and passed_turns == len(case["turns"]),
        "passed_turns": passed_turns,
        "turns": turn_rows,
        "failures": failures,
    }


def run_eval(client, only: list[str] | None = None) -> dict:
    tenant = _prepare(client)
    cases = [c for c in load_cases() if not only or c["id"] in only]
    results = [run_case(client, tenant, case) for case in cases]
    turns = [row for case in results for row in case["turns"]]
    n_turns = len(turns) or 1
    return {
        "cases": results,
        "passed": sum(1 for case in results if case["passed"]),
        "total": len(results),
        "avg_tool_calls": sum(row["tool_calls"] for row in turns) / n_turns,
        "avg_tokens": sum(row["tokens"] for row in turns) / n_turns,
    }


def print_report(report: dict, label: str) -> None:
    for case in report["cases"]:
        mark = "PASS" if case["passed"] else "FAIL"
        print(f"{mark}  {case['id']:32s} {case['passed_turns']}/{len(case['turns'])}")
        for fail in case["failures"]:
            print(f"        - {fail}")
    print(
        f"\n{report['passed']}/{report['total']} cases passed  ({label})\n"
        f"average tool calls per turn: {report['avg_tool_calls']:.2f}\n"
        f"average tokens per turn: {report['avg_tokens']:.1f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="in-process API with the stand-in model")
    ap.add_argument("--base-url", help="live API base URL")
    ap.add_argument("--api-key", help="admin or service key for the live API")
    ap.add_argument("--only", action="append", help="case id(s) to run")
    ap.add_argument("--json", help="write the full report here")
    args = ap.parse_args()

    if args.fake:
        client = FakeClient()
        label = "fake"
    elif args.base_url and args.api_key:
        client = LiveClient(args.base_url, args.api_key)
        label = args.base_url
    else:
        sys.exit("Use --fake, or --base-url and --api-key for a live endpoint.")

    try:
        report = run_eval(client, args.only)
    finally:
        client.close()
    print_report(report, label)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if report["passed"] != report["total"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
