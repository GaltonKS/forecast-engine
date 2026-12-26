# QuickBooks Online integration plan

Status: proposed 2026-12-26. Nothing here is built yet. Follows `docs/mobile-api-plan.md` and `docs/conversation-plan.md` (both built). Product decision: connect directly to Intuit, no unified-API vendor (mobileApp `docs/product-plan.md` section 10).

## Goal

An owner taps **Connect QuickBooks**, signs in at Intuit, and within minutes sees their real numbers in the app and can ask Galton about them. After that, data stays current with no work from them, and a broken connection is obvious and one tap to fix.

## Why it fits the engine as it is

The engine already stores exactly what QuickBooks reports give us:

- **Monthly P&L lines** → `accounts` + `actuals` with categories `revenue`, `cogs`, `opex`, `other`, `depreciation`, `interest`, `tax`.
- **Month-end balances** → the same tables with `cash`, `receivables`, `inventory`, `fixed_assets`, `other_assets`, `payables`, `debt`, `other_liability`, `tax_payable`, `equity`.
- `Account.source` already exists (`"csv"` today). QuickBooks accounts get `"quickbooks"`.

So the sync's job is: **QuickBooks reports → line items → the existing tables → `schedule_refresh`**. Everything downstream (baselines, Overview, cash forecast, conversation tools like `get_books_detail`) works unchanged.

## Decisions

### Read from reports, not transactions
Use the Reports API's `ProfitAndLoss` and `BalanceSheet`, by month, plus the `Account` list for types. One report call covers many months, the numbers match what the owner and their accountant see in QuickBooks, and we never rebuild accounting logic from raw transactions. Transaction-level data (invoices, customers) comes later, only for features that need it (late invoices).

Things to handle (from Intuit's Reports API guidance):
- **Cash vs accrual.** Reports follow the company's accounting preference. Read `Preferences` and request the same basis, and record which basis was used.
- **Hidden rows.** By default, reports leave out inactive accounts and accounts with no data. Request them where needed, so a month with zero in an account is stored as 0, not missing.
- **Size limit.** A report response has a hard cell limit. Request in chunks of 12 months.
- **Reports v2.** Intuit is moving the Reports API to a new service with some response differences. Parse defensively, and test with their migration parameter before go-live.

### Map accounts by QuickBooks id, stored in a new table
QuickBooks account names change (owners rename accounts) and repeat across parents ("Fuel" under two expense groups). So each QuickBooks account is tracked by its QuickBooks `Id` in a new `qb_account_map` table that points at our `accounts` row. The `accounts.name` is the QuickBooks `FullyQualifiedName` (for example `Vehicle:Fuel`), which is unique within a company, and it is updated when the owner renames the account.

This needs **no change to existing tables**, so it works with `create_all` today. See the Alembic note below.

### Category mapping
Automatic from QuickBooks `AccountType` and `AccountSubType`:

| QuickBooks AccountType | Category | Notes |
|---|---|---|
| Income | revenue | |
| Cost of Goods Sold | cogs | |
| Expense | opex | subtype Depreciation → depreciation; interest subtypes → interest; income tax subtypes → tax |
| Other Income | other | positive |
| Other Expense | other | negative; interest subtypes → interest |
| Bank | cash | |
| Accounts Receivable | receivables | |
| Other Current Asset | other_assets | subtype Inventory → inventory |
| Fixed Asset | fixed_assets | |
| Other Asset | other_assets | |
| Accounts Payable | payables | |
| Credit Card | other_liability | flag for review: some owners treat it as debt |
| Other Current Liability | other_liability | income tax subtypes → tax_payable; loan subtypes → debt (flag) |
| Long Term Liability | debt | |
| Equity | equity | |

Anything not in the table, or marked "flag", gets `needs_review = true`. Reviewed mappings are never overwritten by a later sync.

### Tokens
Facts from Intuit's documentation:
- **Scope:** `com.intuit.quickbooks.accounting` is the scope for accounting data. **There is no read-only accounting scope**: it grants access to all accounting endpoints. (Correction to the earlier product plan, which said "read-only scope".) Our code never writes to QuickBooks, and the code review and tests enforce that (no POST/PUT to the accounting API anywhere in the client).
- **Access tokens** last one hour.
- **Refresh tokens** last 100 days, rolling, and are replaced on use: always store the newest one. Intuit has also changed its refresh-token policy to add a maximum lifetime (reported as 5 years); read the `x_refresh_token_expires_in` value from every response rather than assuming a number.

How we store them:
- Encrypted at rest with a key from an environment variable (`QB_TOKEN_KEY`), never logged, never sent to the app.
- Refresh under a per-company lock in Valkey, so two workers never refresh the same token at once and lose the rotated one.
- A daily job refreshes any token not used in the last 24 hours, so quiet companies never hit the 100-day expiry.

### Keeping data current
- **Webhooks** (account and transaction changes) trigger a resync of the affected months. Verify every webhook with the `intuit-signature` header: an HMAC-SHA256 of the body using the app's verifier token. Reject anything that fails.
- **Nightly:** resync the current and previous month for every connected company (catches anything webhooks missed).
- **Weekly:** resync the last 24 months (catches back-dated entries and closed-period edits).
- Each resync replaces the months it covers in one transaction, then calls `schedule_refresh`.

### Rate limits and cost
- Intuit limits calls per company (realm). Limit ourselves per realm in Valkey, with backoff on HTTP 429, so one company never blocks another.
- Reads may count against the App Partner Program's metered CorePlus credits. Log every call (endpoint, realm, count) in `qb_sync_runs` so usage is known before deciding on a tier. Check Intuit's API classification article for which endpoints are metered.

### One source at a time
When QuickBooks is connected, CSV uploads for that company return 409 ("Your books come from QuickBooks now. Disconnect it to upload files instead."). On first connect, QuickBooks data replaces CSV data for the months it covers; CSV-only months older than the QuickBooks history are kept. Disconnecting stops syncing and keeps the data already synced.

### Data retention
QuickBooks data is client financial data, like uploads. Store account names and monthly amounts only in this plan: no customer or vendor names. The later late-invoices feature needs customer names, and that is a retention decision to make then (see `ARCHITECTURE.md`, Data retention).

### Alembic (migrations): why it comes up, and why this plan doesn't depend on it
`ARCHITECTURE.md` says: "Tables are created with `create_all`, which adds new tables but never changes existing ones. The next change to an existing column needs Alembic."

- **What that means:** today the database can only gain new tables. Changing an existing table (adding a column to `accounts`, changing a constraint) would need hand-written SQL run against production, which is risky now that the pilots' data lives there.
- **What Alembic gives:** versioned, reviewed schema changes that run the same way on every environment at deploy time, with a record of what changed.
- **This plan** puts all QuickBooks data in new tables and uses existing columns (`Account.source`), so it **does not need Alembic**.
- **Recommendation:** still add it soon (Task 0.1, optional and independent). It is cheapest now, with two tenants and little data, and the next change to an existing table will need it anyway.

## Endpoints

Same conventions as `mobile-api-plan.md` (camelCase, plain-language `detail`, tenant isolation with 404).

| # | Method and path | Returns | Who |
|---|---|---|---|
| Q1 | `POST /tenants/{id}/connections/quickbooks/start` | `{authorizeUrl}` | user |
| Q2 | `GET /oauth/quickbooks/callback?code&state&realmId` | redirect to `galtonks://connections?result=connected\|error` (or a small "you can close this page" page for laptop sign-in) | Intuit redirect |
| Q3 | `DELETE /tenants/{id}/connections/quickbooks` | 204 | user, service, admin |
| Q4 | `POST /webhooks/quickbooks` | 200 | Intuit (signature checked) |
| Q5 | `POST /tenants/{id}/connections/quickbooks/sync` | `{runId}`, 202; at most 4 a day per tenant | user, service, admin |
| Q6 | `GET /tenants/{id}/connections/quickbooks/mapping` | accounts with category and `needsReview` | service, admin |
| Q7 | `PUT /tenants/{id}/connections/quickbooks/mapping` | updated mapping; triggers resync | service, admin |
| Q8 | `GET /oauth/quickbooks/disconnected` | a page confirming the disconnect | Intuit "Disconnect URL" |

- **Q1 `state`:** random, stored in Valkey for 10 minutes with tenant and user, single use. Q2 rejects missing, expired, reused or mismatched state.
- **Q2** fails safely if the `realmId` is already connected to another tenant (409, plain message), so one QuickBooks company can't feed two tenants.
- **Existing endpoint 12** (`GET /connections`) returns a `quickbooks` row when connected, with `status` `connected`, `syncing` or `needs_attention` (token expired or revoked, or mapping needs review), and a plain `message`.

## Data model (new tables only)

| Table | Columns |
|---|---|
| `qb_connections` | tenant_id (PK, FK, cascade), realm_id (unique), environment (`sandbox`/`production`), access_token_enc, refresh_token_enc, access_expires_at, refresh_expires_at, accounting_basis, status, last_sync_at, last_error, connected_by (FK users, set null), connected_at, disconnected_at |
| `qb_account_map` | tenant_id (FK, cascade), qb_account_id, account_id (FK accounts, cascade), qb_type, qb_subtype, category, needs_review, reviewed_at; PK (tenant_id, qb_account_id) |
| `qb_sync_runs` | id, tenant_id (FK, cascade), kind (`backfill`/`webhook`/`nightly`/`weekly`/`manual`), status, months_from, months_to, api_calls, started_at, finished_at, error |

## Testing without Intuit keys

There are no sandbox keys yet, so everything is built against a **fake Intuit server**: an `httpx.MockTransport` (the LLM client already uses this pattern) serving recorded responses shaped like Intuit's documented JSON: OAuth token responses, `Account` queries, `Preferences`, monthly `ProfitAndLoss` and `BalanceSheet` reports, webhook payloads with valid and invalid signatures, and error cases (401 expired token, 429, `invalid_grant`). Task 3.1 runs the same flows against a real sandbox company once keys exist.

## Tasks

Same task-card format as the other plans. Each card owns its files, so tasks in a wave can run in parallel.

### Task 0.1 — Alembic baseline (optional, recommended)
Owns: alembic.ini, migrations/ (new), app/db setup, docs/DEPLOY.md, docs/ARCHITECTURE.md
Goal: Versioned schema changes from here on, with no change to today's schema.
Done when:
- [ ] A baseline migration matches the current models exactly (autogenerate shows no diff)
- [ ] Deploy runs `alembic upgrade head`; existing production databases are stamped at the baseline, not recreated
- [ ] "No migrations" note in `ARCHITECTURE.md` replaced
Decided already: not a blocker for any other task here.

### Task 0.2 — Intuit app setup (Lonnie, not code)
Goal: Sandbox app ready so Task 3.1 can run.
Done when:
- [ ] Intuit developer app created with the Accounting scope; sandbox company created
- [ ] Redirect URI (Q2), Disconnect URL (Q8) and webhook endpoint (Q4) registered for sandbox
- [ ] Sandbox client ID, secret and webhook verifier token set as environment variables on staging (`QB_CLIENT_ID`, `QB_CLIENT_SECRET`, `QB_WEBHOOK_VERIFIER`, `QB_ENVIRONMENT=sandbox`), never pasted in chat or committed
- [ ] Production-key questionnaire started (it gates Task 3.3)

### Task 0.3 — Contracts, tables, fake Intuit server
Owns: app/mobile_schema.py (new models only), app/models.py (new tables only), app/routes/quickbooks.py (new, stubs), tests/fakes/intuit.py (new), tests/fixtures/intuit/ (new), tests/test_quickbooks_stubs.py
Goal: Q1 to Q8 exist as stubs in the exact shapes, the new tables exist, and the fake Intuit server serves every response the later tasks need.
Done when:
- [ ] Stubs marked `X-Stub: true`; a test checks each against the models
- [ ] Fixtures cover a small service company with 26 months of history, cash basis, one renamed account, one inactive account with history, a credit card and a loan
- [ ] The fake server can return 401, 429 and `invalid_grant` on demand

### Task 1.1 — OAuth connect and token store
Owns: app/quickbooks/oauth.py (new), app/quickbooks/tokens.py (new), app/routes/quickbooks.py (Q1, Q2, Q3, Q8), tests/test_qb_oauth.py
Goal: Connect, store, refresh and disconnect, safely.
Depends on: 0.3
Done when:
- [ ] State is single-use, expires in 10 minutes, and is bound to tenant and user; each failure case tested
- [ ] Tokens encrypted at rest; a test checks no token appears in logs or API responses
- [ ] Refresh stores the rotated refresh token and its expiry atomically under a Valkey lock; two concurrent refreshes don't lose a token
- [ ] `invalid_grant` sets status `needs_attention` and stops syncing
- [ ] A realm already connected to another tenant gives 409
- [ ] Disconnect revokes at Intuit, deletes tokens, keeps synced data
Ask before adding a dependency (for example `cryptography` for encryption).

### Task 1.2 — Intuit API client
Owns: app/quickbooks/client.py (new), tests/test_qb_client.py
Goal: One read-only client for the calls we need: `Preferences`, `Account` query (paged), `ProfitAndLoss` and `BalanceSheet` by month.
Done when:
- [ ] Sandbox or production base URL from `QB_ENVIRONMENT`; `minorversion` pinned in one place
- [ ] Per-realm rate limiting in Valkey, backoff on 429, one retry after refreshing on 401
- [ ] Every call counted into the current `qb_sync_runs` row
- [ ] The client has no method that writes to QuickBooks, and a test checks no non-GET request is ever sent to the accounting API

### Task 1.3 — Account mapping
Owns: app/quickbooks/mapping.py (new), app/routes/quickbooks.py (Q6, Q7), tests/test_qb_mapping.py
Goal: QuickBooks accounts mapped to categories by the table above, tracked by QuickBooks id.
Done when:
- [ ] Every row of the mapping table tested, including subtypes
- [ ] Renamed accounts update `accounts.name` and keep their history
- [ ] Unknown or flagged types set `needs_review`; reviewed mappings survive later syncs
- [ ] Changing a mapping (Q7) triggers a resync

### Task 1.4 — Backfill sync
Owns: app/quickbooks/sync.py (new), app/quickbooks/reports.py (new, report parsing), tests/test_qb_sync.py
Goal: After connect, load up to 36 months of P&L and balances into `accounts` and `actuals`, then refresh the baseline.
Depends on: 1.1, 1.2, 1.3
Done when:
- [ ] Reports requested in the company's accounting basis, 12 months at a time, including zero and inactive rows needed for complete months
- [ ] Report rows parsed into line items with the right sign per category (tested against fixtures, including sub-account nesting and section totals that must not be double counted)
- [ ] Months written in one transaction; a failed run leaves the old data untouched
- [ ] CSV data replaced for overlapping months; older CSV-only months kept
- [ ] `schedule_refresh` called at the end; the Overview shows QuickBooks numbers in the test
- [ ] The partly finished month is labelled as "month to date" and not used as a full actual month by the forecast (decide the cutoff rule in this task and record it here)

### Task 2.1 — Staying current
Owns: app/routes/quickbooks.py (Q4, Q5), app/quickbooks/schedule.py (new), app/worker.py (beat schedule only), tests/test_qb_webhooks.py
Goal: Webhooks, nightly and weekly resyncs, manual sync, daily token keep-alive.
Depends on: 1.4
Done when:
- [ ] Webhook signature checked (valid, invalid, missing); payloads for unknown realms ignored
- [ ] Bursts of webhooks for one company collapse into one resync
- [ ] Nightly (current and previous month) and weekly (24 months) jobs scheduled; tokens unused for 24 hours refreshed daily
- [ ] Manual sync capped at 4 a day per tenant

### Task 2.2 — Connection health in the app
Owns: app/routes/connections.py, tests/test_connections.py
Goal: Endpoint 12 shows the QuickBooks row with the right status and message, and the owner is told when it breaks.
Done when:
- [ ] Statuses `connected`, `syncing`, `needs_attention` with plain messages ("Reconnect QuickBooks to keep your numbers current.")
- [ ] A push alert (existing `push_alerts`) when a connection moves to `needs_attention`, at most once a day
- [ ] CSV upload returns 409 while QuickBooks is connected

### Task 2.3 — Isolation and security pass
Owns: tests/test_isolation.py (QuickBooks routes), tests/test_qb_security.py
Goal: Tenant A can't start, read, sync, map or disconnect tenant B's connection (404), webhooks for B never touch A, and no token, code or financial figure is logged.

### Task 3.1 — Sandbox run
Needs: Task 0.2 done
Goal: The full flow against a real sandbox company.
Done when:
- [ ] Connect from the app on a phone, backfill, Overview shows sandbox numbers that match QuickBooks' own P&L and Balance Sheet for 3 sample months
- [ ] Edit a transaction in the sandbox; the webhook resync updates the number
- [ ] Revoke access in QuickBooks; status becomes `needs_attention`; reconnect works
- [ ] API calls per company per day recorded, for the tier decision

### Task 3.2 — App: connect flow (in `GaltonKS/mobileApp`)
Goal: Systems screen: Connect button → system browser (Q1 URL) → deep link back → syncing state → connected. Reconnect from the `needs_attention` state. "Send me a link" for owners who sign in to QuickBooks on a laptop.

### Task 3.3 — Production
Needs: production keys from Intuit
Done when:
- [ ] Production redirect, disconnect and webhook URLs registered; production env vars set
- [ ] Both pilot companies connected; their numbers checked against QuickBooks with the owner
- [ ] CSV uploads for them retired

## Later
- Invoices and customers (CDC or queries) for a `list_late_invoices` conversation tool, after the retention decision on customer names.
- Classes and locations, for companies whose units (technicians, trucks, chairs) live there.
- QuickBooks App Store listing and the App Partner Program tier, once usage numbers from Task 3.1 are known.

## Open questions
1. How many months of history to backfill: 24 or 36?
2. Which pilot connects first?
3. Should the owner see the mapping review in the app, or does GaltonKS staff do it at onboarding? (This plan assumes staff, via Q6 and Q7.)
