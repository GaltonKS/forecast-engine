# Conversation plan: Galton talks first, the engine does the math

Status: proposed 2026-12-25. Nothing here is built yet. Follows `docs/mobile-api-plan.md` (Tasks 0.1 to 2.1 done).

## Why

Today a question is one shot: `llm/prompt.py` sends the company context plus the current prompt only, the model must return one `LLMOutput` scenario, and after `MAX_ATTEMPTS` (2) the job fails with `LLMBadOutput`. That works for one or two well-phrased questions. It breaks on:

- **Follow-ups.** "What about March instead?" arrives with no history and no previous scenario.
- **Odd phrasing.** Vague questions, two questions in one, "why?", or small talk don't fit the scenario schema.
- **Dead ends.** Anything unusable ends as an error sentence from `llm/answer.py` instead of a reply.

People move between talking and calculating. Galton should too.

## Decision

**Flip the logic: the conversation comes first, and the engine and the books are tools the conversation calls.**

```
Owner's message
   ↓
Galton (model API): reads the conversation and the current scenario, decides the next step
   ├─ reply: clarify, explain, ask back, answer
   ├─ look up: numbers and book detail (from Postgres, never live QuickBooks calls)
   ├─ calculate: engine tools (run, modify, compare scenarios)
   └─ repeat, up to the step limit
   ↓
Reply text + result cards, every number checked against tool results
```

**What stays the same (rules from `mobile-api-plan.md`):**
- **The engine does the math.** The model never produces a figure the user reads that a tool did not return. Cards (ranges, comparisons) are written by code from tool results, as `llm/answer.py` does today.
- **Tenant isolation:** every tool runs scoped to the caller's tenant; another tenant's ids give 404.
- **Plain-language errors:** the user never sees internal error text.
- **The existing `/questions` and `/query` endpoints keep working** until the app has switched.

## Design

### Agent loop (`llm/agent.py`)
Each turn runs in the worker as a job (like `query` today):

1. Build messages: system prompt (company context from `llm/prompt.py`, the tool list, the rules), the conversation so far, the current scenario, and the new message.
2. Ask the model for the **next action**: either `reply` (text) or `call` (tool name + arguments).
3. On `call`: validate the arguments, run the tool, append the result, go to 2.
4. On `reply`: run the number check (below), build cards, finish the turn.

Limits: at most **6 tool calls** and **45 seconds** per turn (settings). When a limit is hit, Galton replies with what it has, or asks the owner to narrow the question.

**How the model chooses an action.** Two ways, decided by Task 0.1:
- **Native tool calling** (`tools` in `/chat/completions`), if the Modal Model API and the model (`Qwen/Qwen4-35B-A3B` today, see `docs/DEPLOY.md`) support it reliably.
- **Structured action**: the model returns `{"action": "reply" | "call", "text"?, "tool"?, "args"?}` under the guided JSON the client already supports (`LLM_GUIDED`). This works with `chat_json` as it is, so it is the default if native tools are flaky.

### Tools (`llm/tools.py`)
Thin wrappers over code that exists. Each has a Pydantic argument model (shown to the model as JSON schema) and returns a compact JSON result with ids.

| Tool | Does | Built on |
|---|---|---|
| `get_numbers` | Headline metrics and the cash band at a horizon | `app/baseline.py`, overview metric catalog |
| `get_books_detail` | Monthly lines by category or account, receivables and payables | actuals tables now; QuickBooks tables later |
| `run_scenario` | Run one or more scenarios (overrides + dated adjustments) | `llm/interpret.convert` checks + engine scenario comparison |
| `modify_scenario` | Change the current scenario ("March instead", "$6k pay") and rerun | same, starting from the stored scenario |
| `compare_scenarios` | Compare two stored scenarios | engine comparison |
| `explain_assumptions` | Drivers, adjustments and warnings behind a result | interpretation assumptions + `convert` warnings |

`save_idea` is **not** a model tool. Saving stays a user action in the app (endpoint 11), so the model can never write on the owner's behalf.

The current scenario lives in the conversation state. `run_scenario` and `modify_scenario` replace it. Every result gets a short id (`r1`, `r2`, …) so the reply and cards can point at it.

### Number check (`llm/verify.py`)
Before a reply is sent:
- Find every number in the reply text (money, percents, counts, months).
- Each must match a value in this turn's tool results, after the same formatting as `llm/answer.money`, or be a value the owner typed.
- On a mismatch: regenerate the reply once with the mismatch named. If it still fails, send code-written text only ("Here's what I found:") plus the cards.

### Reply shape
```
Turn { id, status: queued|running|done|failed, message, createdAt,
       reply?: { text, cards: Card[], suggestions: string[] }, error? }
Card = { kind: "range", resultId, range, rangeLabel }
     | { kind: "comparison", resultIds, rows: [{label, value}] }
     | { kind: "metrics", metrics: Metric[] }
```
`text` is the model's words after the number check. `cards` are written by code. `suggestions` are 0 to 3 follow-up questions (no numbers allowed in them).

### Conversation state and retention
`ARCHITECTURE.md` (Data retention) says prompts and figures sent to the model are **not retained**. Multi-turn needs history, so this has to be decided (Task 0.1):
- **Option A (default proposal): the app keeps the transcript.** Each request sends the recent messages (last 12) with the new one. The server stores only the conversation id, tenant, user, the current scenario (overrides and adjustments, no free text) and the result ids, for 30 days. Nothing the owner typed is stored server-side.
- **Option B: the server keeps the transcript** for 30 days, with delete on request. Simpler for the app, but changes the retention rule, which must be updated in `ARCHITECTURE.md`.

### Endpoints (camelCase, same conventions as `mobile-api-plan.md`)
| # | Method and path | Returns | Who |
|---|---|---|---|
| C1 | `POST /tenants/{id}/conversations` | `{id, createdAt}` | user, service, admin |
| C2 | `POST /tenants/{id}/conversations/{cid}/turns` body `{message, history?}` | `Turn`, 202 | user, service, admin |
| C3 | `GET /tenants/{id}/conversations/{cid}/turns/{turnId}` | `Turn` | user, service, admin |

`history` is used only under Option A. The per-tenant daily cap moves from questions to turns (default 150 turns a day), counted in Valkey. Each turn logs token counts and tool calls (no text) for cost tracking.

## Tasks

Same task-card format as `mobile-api-plan.md`. Each card owns its files, so tasks in the same wave can run in parallel.

### Task 0.1 — Spike: model tool use, retention decision, baseline evals
Owns: scripts/spike_tools.py (new), llm/evals_conversations.json (new), docs/conversation-plan.md (decisions only)
Goal: Know which action mode to build on, settle retention, and measure today's failure rate.
Done when:
- [ ] `scripts/spike_tools.py` tries native `tools` and the structured action against the configured model on 10 turns; results recorded here
- [x] `llm/evals_conversations.json` holds at least 15 multi-turn conversations from the sample data: follow-ups ("March instead"), two questions in one, vague questions, "why?", off-topic, and a question the engine can't answer
- [x] Each case lists per turn: expected tool calls (name + key args), numbers the reply may contain, and phrases it must not contain
- [ ] Current `/query` scored on the first turn of each case, so we have a before number
- [x] Retention option (A or B) chosen and written under Decisions below

### Task 0.2 — Contracts and stubs
Owns: app/mobile_schema.py (new models only), app/routes/conversations.py (new), app/models.py (new tables only), tests/test_conversation_stubs.py
Goal: C1 to C3 exist and return sample `Turn` data in the exact shape, so the app can build the new Ask screen against staging.
Done when:
- [ ] Models for `Conversation`, `Turn`, `Reply`, `Card` in camelCase
- [ ] New tables: `conversations` (id, tenant_id, user_id, created_at, scenario JSON, results JSON, expires_at) and `conversation_turns` (id, conversation_id, status, reply JSON, error, tool_calls, prompt_tokens, completion_tokens, created_at)
- [ ] Stubs marked with `X-Stub: true`; a test checks them against the models

### Task 1.1 — Tools
Owns: llm/tools.py (new), tests/test_tools.py
Goal: The six tools in the table, each tenant-scoped, with argument models and compact results.
Done when:
- [ ] Each tool tested on sample data with a fixed seed; the same inputs give the same numbers
- [ ] `modify_scenario` applies a partial change to the stored scenario and keeps the rest
- [ ] Bad arguments return a short error result the model can read and correct, never an exception out of the loop
- [ ] Another tenant's result ids return "not found"

### Task 1.2 — Agent loop
Owns: llm/agent.py (new), llm/client.py (tool or action call only), llm/prompt.py (system prompt for the loop), app/jobs.py (`turn` job kind), tests/test_agent.py
Goal: One turn = model ↔ tools until a reply, inside the limits, run as a worker job.
Depends on: 0.1 (action mode), 1.1
Done when:
- [ ] Works against the fake LLM server in tests for: direct reply, one tool call, a follow-up that uses `modify_scenario`, a bad tool argument then a correction, and hitting the step limit
- [ ] Never fails a turn because the model's output was unusable: after retries it replies with a clarifying question
- [ ] Token counts and tool names saved per turn; no message text in logs

### Task 1.3 — Number check and cards
Owns: llm/verify.py (new), llm/answer.py (card builders), tests/test_verify.py
Goal: No number reaches the owner unless a tool produced it.
Done when:
- [ ] Money, percent, count and month formats extracted and matched, including "$128K", "$1.7M", "14.2%", "3 invoices"
- [ ] Mismatch → one regeneration → fallback text; each path tested
- [ ] Cards built only from tool results

### Task 1.4 — Conversation endpoints for real
Owns: app/routes/conversations.py, app/conversation_state.py (new), tests/test_conversations.py
Goal: Replace the C1 to C3 stubs with the loop, state and retention from 0.1.
Depends on: 0.2, 1.2, 1.3
Done when:
- [ ] Turns queue, run and poll like questions do today; stale turns expire like jobs
- [ ] State stored per the retention decision; expired conversations purged nightly
- [ ] Daily turn cap per tenant; a friendly `detail` when hit

### Task 2.1 — Evals in the loop
Owns: scripts/eval_conversations.py (new), tests/test_eval_conversations.py
Goal: Score every conversation in `evals_conversations.json` (tool calls right, numbers verified, banned phrases absent) against a real endpoint, and against the fake server in CI.
Done when:
- [x] One command prints pass rate per case and overall, plus average tool calls and tokens per turn
- [ ] Pass rate recorded here before Task 2.2 ships

Fake server (`python scripts/eval_conversations.py --fake`): 16/16 cases, average 0.91 tool calls and 228.8 tokens per turn. Live endpoint pass rate still needs `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`.

### Task 2.2 — App switch and isolation
Owns: tests/test_isolation.py (conversation routes), docs/mobile-api-plan.md (pointer to this plan)
Goal: The mobile app's Ask screen uses C1 to C3 (change made in `GaltonKS/mobileApp`); isolation tests cover the new routes.
Done when:
- [ ] Tenant A's session gets 404 on tenant B's conversations and turns, and can't use B's result ids in tools
- [ ] `/questions` still works for older app builds

### Later (with the QuickBooks work)
- `get_books_detail` reads the QuickBooks sync tables (invoices, customers, classes) instead of uploaded actuals.
- New tools as needed: `list_late_invoices`, `top_customers`. QuickBooks is never called live from a turn; the sync keeps Postgres current.

## Decisions
- 2026-12-25: conversation-first, engine and books as tools. Model API (not self-hosted GPU) for cost and speed.
- 2026-12-25: retention **Option A**. The app keeps the transcript and sends the last 12 messages with each turn. The server stores conversation id, tenant, user, the current scenario (overrides and adjustments, no free text) and result ids, for 30 days. Nothing the owner typed is stored server-side. `ARCHITECTURE.md` keeps "prompts and figures sent to the model: not retained".
- Pending (Task 0.1): action mode. `scripts/spike_tools.py --fake` matches 10/10 turns in both native `tools` and structured action. Native calls now use the same argument schemas as `llm/tools.py`, and a step with several tool calls is sent back as one assistant message. The live run against `Qwen/Qwen4-35B-A3B` still needs `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`. Until that run, Task 1.2 should default to the structured action (`chat_json` + `LLM_GUIDED`), as this plan already says.
- Pending (Task 0.1): `/query` before-number on the first turn of each case in `llm/evals_conversations.json` (`python scripts/spike_tools.py --baseline`). `python scripts/spike_tools.py --fake --baseline` checks the scorer with a stand-in `/query` model; that stand-in score is not the before-number. The live before-number needs the same credentials as the spike.

## Open questions
1. Should Galton say when it is unsure the engine supports a question, or always try a scenario first?
2. Turn cap and cost: is 150 turns per tenant per day right for the pilots?
3. Do the pilots want saved conversations, or only saved ideas?
