# Mobile app API plan

Next: see `docs/conversation-plan.md` (Galton as a conversation that calls the engine) and `docs/quickbooks-plan.md` (QuickBooks Online integration). The Ask screen moves to C1–C3: `POST /tenants/{id}/conversations`, `POST /tenants/{id}/conversations/{cid}/turns`, and `GET /tenants/{id}/conversations/{cid}/turns/{turnId}`. `/questions` stays for older app builds.

Status: Task 0.1 done 2026-12-22 (stubs marked with an `X-Stub: true` header); Task 1.1 done 2026-12-22; Task 1.2 done 2026-12-24; Task 1.3 done 2026-12-24; Task 1.4 done 2026-12-24; Task 1.5 done 2026-12-24; Task 2.1 done 2026-12-24. The backend work the GaltonKS mobile app (`GaltonKS/mobileApp`) needs from this engine.

## Decision

**The mobile app calls forecast-engine directly, and forecast-engine gains user accounts, sessions, company settings, saved ideas and the usage log** (decided 2026-12-04).

This changes two of the Nov 26 decisions in `ARCHITECTURE.md` for the mobile app:
- **Decision 1 (a separate Pilot database for per-company records):** those records now live in this engine's database instead.
- **Decision 3 (user accounts per company):** still holds, but the accounts are built here rather than in a Pilot server.

Task 0.1 below records this in `ARCHITECTURE.md`. A shared web Pilot app can use the same user endpoints later, rather than building its own.

**What stays the same:**
- **The engine does the math, and code writes the numbers.** The model never writes a number the user reads; answers are written by code from engine results.
- **Tenant isolation:** a caller that may not see a tenant gets the same 404 as for a tenant that doesn't exist.
- **API keys are for servers and admin only.** They must never ship inside the app. The app signs in as a user and gets a session token.

## What the app expects

The app's contract is `src/types/index.ts` in `GaltonKS/mobileApp`. It already runs against a mock with these exact shapes, so the endpoints below return those shapes field for field.

**Conventions for the new endpoints:**
- JSON in **camelCase**, to match the app's types. Use a Pydantic `alias_generator=to_camel` base model for new response models; existing endpoints keep snake_case.
- Dates and times as ISO 8601 strings in UTC. Money as plain numbers in dollars.
- Errors as `{"detail": "<plain-language sentence>"}`. The app shows `detail` to the user, so write it for a business owner, not a developer.
- Every tenant route is under `/tenants/{tenant_id}/...`. The app takes the tenant id from its session.
- Auth: `Authorization: Bearer <session token>`.

### Endpoints

| # | Method and path | Returns (app type) | Who can call | Exists today? |
|---|---|---|---|---|
| 1 | `POST /auth/sign-in` | `Session` | anyone | No |
| 2 | `POST /auth/sign-out` | 204 | user | No |
| 3 | `GET /tenants/{id}/config` | `TenantConfig` | user, service, admin | No |
| 4 | `PUT /tenants/{id}/config` | `TenantConfig` | service, admin | No |
| 5 | `GET /tenants/{id}/overview` | `Overview` | user, service, admin | No |
| 6 | `GET /tenants/{id}/cash-forecast?horizon=3m` | `Forecast` | user, service, admin | Partly (`/forecasts`, different shape) |
| 7 | `POST /tenants/{id}/questions` | `QueryJob` | user, service, admin | Partly (`/query`, different shape) |
| 8 | `GET /tenants/{id}/questions/{job_id}` | `QueryJob` | user, service, admin | Partly (`/jobs/{id}`) |
| C1 | `POST /tenants/{id}/conversations` | `Conversation` | user, service, admin | Yes |
| C2 | `POST /tenants/{id}/conversations/{cid}/turns` | `Turn`, 202 | user, service, admin | Yes |
| C3 | `GET /tenants/{id}/conversations/{cid}/turns/{turnId}` | `Turn` | user, service, admin | Yes |
| 9 | `GET /tenants/{id}/saved-ideas` | `SavedIdea[]`, newest first | user, service, admin | No |
| 10 | `GET /tenants/{id}/saved-ideas/{idea_id}` | `SavedIdea` | user, service, admin | No |
| 11 | `POST /tenants/{id}/saved-ideas` | `SavedIdea`, 201 | user | No |
| 12 | `GET /tenants/{id}/connections` | `Connection[]` | user, service, admin | No |
| 13 | `POST /tenants/{id}/usage-events` | 204 | user | No |
| 14 | `POST /tenants/{id}/users` | `User` | service, admin | No |

### Endpoint details

**1. Sign in.** Body `{"email", "password"}`.
- Returns `{token, user: {id, firstName, email}, tenantId, expiresAt}`.
- A wrong password and an unknown email both return 401 with the same message ("Check your email and password and try again."), so the response doesn't reveal which emails exist.
- Lock an email for 15 minutes after 10 failed attempts. Count failures in Valkey so the limit holds across instances.

**2. Sign out.** Revokes the session token used for the call. Calling it twice is harmless.

**3–4. Company config.**
- Returns `{id, name, accentColor, vocabulary, headlineMetrics, panels, starterQuestions, features}`.
- `name` comes from `tenants.name`; the rest comes from the new `tenant_profiles` table.
- A tenant with no profile row gets defaults: `accentColor: null`, an empty vocabulary, headline metrics `["revenue", "grossMargin", "receivables", "payables"]`, all panels, three generic starter questions, and no features.
- `PUT` validates the body. In particular, `headlineMetrics` must name metric ids from the catalog under item 5.
- The profile also holds `cashSafetyLine` (a number or null), which the app doesn't see directly; it feeds item 6.

**5. Overview.**
- Returns `{asOf, cash: {today, range, horizonLabel}, metrics, nextSteps}`.
- Built from the tenant's **current baseline forecast** (see Baseline forecasts below) and its latest actuals. Never computed on request from scratch.
- `cash.today` is cash on hand at the last actual month. `cash.range` is the cash band 3 months out, with `horizonLabel` "in 3 months".
- `metrics` returns every metric in the catalog that the tenant's data supports; the app picks which to show from `headlineMetrics`. Each has `{id, label, value, unit}`, plus `change` (vs the month before) where it makes sense. The server decides `good`.

  | Metric id | Value | Unit | Change good when |
  |---|---|---|---|
  | `revenue` | Last actual month's revenue | usd | up |
  | `grossMargin` | Last month's gross profit ÷ revenue | percent | up |
  | `netIncome` | Last month's net income | usd | up |
  | `receivables` | Month-end receivables | usd | down |
  | `payables` | Month-end payables | usd | n/a (no change shown) |
  | `runwayDays` | Baseline runway in days (p50); omit when beyond the horizon | days | up |
  | `breakeven` | Monthly revenue needed to break even at the current margin and opex | usd | n/a |

- `nextSteps`: exactly two, chosen by rules:
  1. If the baseline gives a 5% or higher chance of cash running out, offer `{"type": "ask", "question": "When could cash get tight?"}`.
  2. Otherwise offer the tenant's first starter question.
  3. Then the newest saved idea (`{"type": "saved"}`), or `{"type": "forecast"}` when there are none.

**6. Cash forecast.** Query `horizon` is `3m`, `6m` or `12m`.
- Returns `{horizon, asOf, unit: "usd", today, mostLikely, safetyLine, points, stats, method}`.
- `points` is one point per month from today: `{date, p10, p50, p90}`, taken from `uncertainty.months[].cash`.
- `safetyLine` comes from the tenant profile.
- `stats` has two tiles: "Lowest likely cash" (the lowest p10 in the horizon, with its month as `detail`) and "Chance cash runs out" (`prob_cash_out` as a percent, using unit `percent`).
- `method` is three to five short plain-language lines from the forecast: which model each line used, how many months of history, and how many simulations.
- Served from the baseline forecast, which is run once at 12 months and sliced to the requested horizon.
- Returns 409 with "Your forecast is still being prepared." when no baseline exists yet.

**7–8. Questions (Ask Galton).** A wrapper over today's `query` jobs, in the app's shape.
- `POST` with body `{"question"}` queues a `query` job and returns `{id, status, question, createdAt}`.
- `GET` returns the same, plus:
  - `result` when the job is done: `{answer, range, rangeLabel, assumptions}`.
  - `error` when it failed: a plain-language sentence, never the internal error text.
- How `result` is built:
  - `answer`: one or two sentences written by code (new `llm/answer.py`) from the comparison. For example: "Cash most likely ends March at $128K (likely range $71K to $176K), $42K less than without the change." The model's `explanation` is not the answer.
  - `range`: the first scenario's cash band at the end of the horizon. A `baseline` intent uses the baseline's cash band.
  - `rangeLabel`: "Cash at the end of March 2027".
  - `assumptions`: the interpretation's `assumptions`, followed by any warnings a business owner needs to see.
- An `unsupported` intent finishes as `failed`, with the model's `unsupported_reason` rewritten into a short sentence.
- Rate limit: 50 questions per tenant per day (configurable), counted in Valkey, because each question uses the GPU model.

**9–11. Saved ideas.** New `saved_ideas` table.
- `POST` takes `{"jobId", "title"?}`. **The server copies the question and result from the finished job**; it never stores numbers the client sends.
- Returns 409 if the job isn't done, and 404 if the job belongs to another tenant.
- `title` defaults to the question.
- Ideas are shared by everyone at the company; `user_id` is stored for the record.

**12. Connections.**
- Until QuickBooks lands, returns one row: `{id, system: "csv", name: "Uploaded files", status: "connected", lastSync}`, where `lastSync` is the latest `actuals.loaded_at`.
- Returns `[]` when nothing has been uploaded.
- QuickBooks rows come with the QuickBooks work (`docs/product-plan.md` section 10 in mobileApp).

**13. Usage events.** Body `{name, at, props?}`.
- Accept only the event names in the app's `UsageEventName`.
- `props`: at most 10 keys, with string values capped at 100 characters.
- Store events in the new `usage_events` table with tenant and user. Per Data retention, events are recorded, never prompts or figures.
- Rate limit: 600 events per user per hour.

**14. Create a user.** Body `{email, firstName, password}`. Admin or service key only.
- Until invites and password reset exist (they need an email sender), this endpoint and a matching `scripts/create_user.py` are how the two pilot companies get their accounts.

### Data model (all new tables)

`create_all` adds new tables but never changes existing ones (see "No migrations" in `ARCHITECTURE.md`). This plan therefore adds tables only and leaves existing ones alone. Bring in Alembic before the QuickBooks work changes `accounts`.

| Table | Columns |
|---|---|
| `users` | id, tenant_id (FK, cascade), email (unique, stored lowercase), first_name, password_hash, created_at, disabled_at |
| `sessions` | id, user_id (FK, cascade), tenant_id, token_hash (unique), prefix, created_at, expires_at, last_used_at, revoked_at |
| `tenant_profiles` | tenant_id (PK, FK, cascade), config (JSON), cash_safety_line (numeric, null), updated_at |
| `baseline_forecasts` | tenant_id (PK, FK, cascade), forecast_id (FK forecasts), refreshed_at, data_loaded_at |
| `saved_ideas` | id, tenant_id (FK, cascade), user_id (FK, set null), job_id, title, question, result (JSON, app `QueryResult` shape), created_at |
| `usage_events` | id, tenant_id (FK, cascade), user_id (FK, set null), name, at, props (JSON), received_at |

**Passwords and tokens:**
- **Passwords:** hashed with `hashlib.scrypt` from the standard library, with a per-user random salt and the parameters stored in the hash string. That avoids a new dependency; switch to argon2 later if preferred.
- **Session tokens:** `fes_` + `secrets.token_urlsafe(32)`, stored as a SHA-256 hash, the same way API keys are.
- **Session length:** 30 days, fixed. Signing in again issues a new token.

### Auth changes

- Extend `authenticate()` in `app/auth.py`: if the bearer token isn't an API key, look it up in `sessions`. A valid, unexpired, unrevoked session returns `Principal("user", tenant_id=..., user_id=...)`.
- A `user` principal may only reach its own tenant, and can't create tenants, manage keys or call admin routes.
- The existing endpoints keep accepting user sessions for the user's own tenant, which is safe because `get_tenant` already checks `may_access`. Upload, `POST /forecasts` (it runs the engine on request), raw jobs and `/query` stay API-key only for now. The app doesn't need them, and keeping them closed shrinks what a stolen phone session can do.
- Throttle `last_used_at` writes to once a minute, as `TOUCH_EVERY` already does for keys.

### Baseline forecasts

Overview and the cash forecast read a stored baseline rather than running the engine on every request.
- **When it runs:** after an actuals upload (as a background job), when `POST /tenants/{id}/baseline/refresh` is called (admin or service), and nightly for every tenant (a Celery beat task).
- **What it runs:** horizon 12 months, simulations at the engine default, fixed seed. That way a refresh with unchanged data gives the same numbers.
- `baseline_forecasts` points at the saved forecast row. The previous baseline stays in place until the new one succeeds.

## Things the mobile app must change

These are contract changes in `GaltonKS/mobileApp`. They need one small app task before Task 2.2 (connect to the API) restarts.

1. **Monthly horizons, not weeks.** `ForecastHorizon` becomes `'3m' | '6m' | '12m'`, and `cash.horizonLabel` becomes "in 3 months". The engine forecasts monthly. A weekly cash range is engine gap 4 in `ARCHITECTURE.md` (it needs the sales-detail work first), so the app shows months until that exists.
2. **Saving an idea sends the job id.** `SaveIdeaInput` becomes `{ jobId: string; title?: string }`, so the server copies the numbers from the job. This follows the rule that every number comes from the server.
3. **Stats can be percentages.** "Chance cash runs out" uses unit `percent`; the app's `StatTile` already allows any `Unit`, so this needs no type change.
4. **The mock must follow 1 and 2,** so the screens keep working until the real API is switched on.

## Tasks

Written in the agent kit's task-card format, so they can go into a `PLAN.md` here if this repo gets the kit. Wave 0 splits `app/main.py` into route files, so the Wave 1 tasks don't all edit the same file.

### Task 0.1 — Contracts, route files and stubs
Owns: app/main.py, app/routes/ (new), app/mobile_schema.py (new), app/models.py (new tables only), docs/ARCHITECTURE.md
Goal: Every endpoint above exists and returns typed sample data in the app's exact shapes, so the mobile app can connect against staging straight away.
Done when:
- [x] Existing routes moved unchanged into `app/routes/` files (keys, tenants, actuals, forecasts, jobs); all existing tests pass
- [x] One stub file per new area: `auth.py`, `tenant_config.py`, `overview.py`, `questions.py`, `saved_ideas.py`, `connections.py`, `usage.py`, each returning sample data
- [x] Response models in `app/mobile_schema.py` match `src/types/index.ts` field for field, in camelCase; a test checks each stub against the models
- [x] New tables created
- [x] Decision recorded in `ARCHITECTURE.md`

### Task 1.1 — User accounts and sessions
Owns: app/auth.py, app/routes/auth.py, scripts/create_user.py, tests/test_auth_users.py
Goal: Real sign-in, sign-out and user sessions (endpoints 1, 2 and 14), plus the user principal.
Done when:
- [x] Sign-in returns a session; wrong password and unknown email give the same 401
- [x] Lockout after 10 failures, counted in Valkey (in memory when there's no broker, for tests)
- [x] Expired, revoked and other-tenant sessions are rejected
- [x] A user can't reach another tenant (404), create tenants or manage keys
Decided already: scrypt from the standard library; 30-day sessions; ask before adding any dependency.

### Task 1.2 — Company config
Owns: app/routes/tenant_config.py, tests/test_config.py
Goal: Endpoints 3 and 4, backed by `tenant_profiles`, with defaults.

### Task 1.3 — Baseline forecast, Overview and cash forecast
Owns: app/baseline.py, app/routes/overview.py, app/worker.py (beat schedule only), tests/test_overview.py
Goal: Stored baselines (refreshed after upload, on request and nightly) and endpoints 5 and 6, built from them.
Done when:
- [x] The metric catalog is computed from engine output and actuals, and each change has a server-decided `good`
- [x] Next steps follow the rules above
- [x] Horizons 3m, 6m and 12m are sliced from one 12-month baseline
- [x] 409 "still being prepared" when no baseline exists
- [x] The same data and seed give the same numbers

### Task 1.4 — Questions in the app's shape
Owns: app/routes/questions.py, llm/answer.py, tests/test_questions.py
Goal: Endpoints 7 and 8, with a code-written `answer`, range, label and assumptions, and the per-tenant daily cap.
Done when:
- [x] Every number in `answer` comes from engine output (tested against the fake LLM server)
- [x] Unsupported and failed jobs return plain-language `error` text

### Task 1.5 — Saved ideas, connections and usage log
Owns: app/routes/saved_ideas.py, app/routes/connections.py, app/routes/usage.py, tests/test_saved_usage.py
Goal: Endpoints 9 to 13.
Done when:
- [x] Saving copies the question and result from the job; a not-done job gives 409, and another tenant's job gives 404
- [x] Event names come from the allowed list; props are capped; the rate limit works

### Task 2.1 — Isolation tests and security pass
Owns: tests/test_isolation.py
Goal: Cover every route (old and new) with a user session from tenant A trying to read or write tenant B. Each must get a 404 and leave B's data untouched. Check that no route logs passwords, tokens or financial figures.

### Task 2.2 — Deploy to staging and production
Goal:
- [ ] New tables exist in production
- [ ] Users created for the two pilot companies with `scripts/create_user.py`
- [ ] Their profiles set: name, accent color, metrics, starter questions, cash safety line
- [ ] Baselines run
- [ ] The app's API URL set in the app's Expo config

Then mobileApp Task 2.2 restarts against the real API.

### Task 3.1 — Push notifications
Owns: app/push.py, app/routes/devices.py, tests/test_push.py
Goal: Phase 2 alerts from the product plan: a question finished, and cash projected below the safety line. Connection-broken waits on QuickBooks.
- The app registers an Expo push token after sign-in (`POST /tenants/{id}/device-tokens`) and forgets it on sign-out.
- Notification text never includes the question, the answer, or any figure.
- Cash alerts fire once when 3-month likely cash falls below the safety line, and stay quiet until cash recovers.

## Open questions

1. **Email sender** for invites and password reset. Until one is chosen, accounts are created by admin and passwords shared by hand.
2. **Data retention:** saved ideas store the question the user typed. The retention table says prompts are "not retained", so either saving counts as consent to keep that one question, or the policy needs updating. Questions that are asked but not saved still sit in `jobs.request`, as today (already listed as a gap).
3. **Session length:** 30 days fixed is a guess. Financial data on a phone might call for shorter sessions, or a device passcode check (product plan section 8).
4. **Daily question cap:** 50 per company is a placeholder until GPU costs are known.
5. **Breakeven and runway definitions:** confirm with the two pilot companies that these match how they think about them (product plan open question 2).
