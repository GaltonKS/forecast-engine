# Deploying the full pipeline

Three things go live, in this order. Each ends with a check, so a problem
shows up at the step that caused it.

1. Render: API, worker, Valkey queue, Postgres
2. Modal: a Model API for `/query` (optional to start; everything else works without it)
3. Your frontend, calling the API from its backend

You'll need accounts on Render and Modal, and this repo on GitHub.

## 1. Render

1. In Render: **New → Blueprint**, pick this repo. If the Blueprint already
   exists, open it and **Sync** so it picks up the current `render.yaml`.
   It creates or updates:
   - `forecast-api`: web service (starter)
   - `forecast-worker`: background worker (default 0.5 CPU / 512 MB). **Paid; no free plan.**
   - `forecast-queue`: Valkey, `noeviction`, private network only. **Paid**, because the free plan doesn't persist queued jobs.
   - `forecast-db`: Postgres

   Everything is created in **Ohio**, next to the Pilot apps on Fly (Chicago).
   Render can't move a resource between regions later. If you already created
   any of these in another region, delete them and let the Blueprint create
   them again (nothing is lost if no real data is in them yet).
2. When prompted:
   - `CORS_ORIGINS`: your frontend's URL(s), comma-separated.
   - `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`: **leave empty for now** (step 2).
3. Wait for both services to deploy, then check the logs:
   - `forecast-api`: `Application startup complete`
   - `forecast-worker`: `celery@... ready`. If it stops at startup with an
     import error, the logs show it; jobs won't run until it's fixed.
4. Copy `API_KEY` from `forecast-api` → **Environment**. This is the **admin
   key**: keep it to yourselves, for managing keys and running the smoke test.
   Apps get their own narrower keys (step 3).

**Check**: from a machine with this repo and `pip install -r requirements.txt`:

```bash
python scripts/smoke_test.py --url https://forecast-api.onrender.com --key "$API_KEY" --skip-query
```

Expect every line to say `PASS` and `Pipeline OK.` The script creates one
tenant called `smoke-test <time>` per run (there's no delete endpoint yet).

## 2. The model on Modal

`/query` uses a Modal Model API: an open-weight model, billed per token, with
no GPU to keep warm and no cold start. Leaving the endpoint in place costs
nothing. You pay only when a question is asked.

1. Install and log in:

   ```bash
   pip install modal && modal setup
   ```

2. Create a proxy token. The secret is shown once. Join the token id and
   secret with a period; that string is `LLM_API_KEY`.

   ```bash
   modal workspace proxy-tokens create --name forecast-engine
   modal workspace proxy-tokens allow <token id> main
   ```

3. Create the shared endpoint:

   ```bash
   modal endpoint create --shared --name forecast-query --model Qwen/Qwen4-35B-A3B
   modal endpoint info forecast-query
   ```

   Copy the service URL. `LLM_BASE_URL` is that URL plus `/v1`.
   `LLM_MODEL` is `Qwen/Qwen4-35B-A3B`.

4. Check the endpoint directly:

   ```bash
   curl "$LLM_BASE_URL/chat/completions" -H "Authorization: Bearer $LLM_API_KEY" \
        -H 'content-type: application/json' \
        -d '{"model":"Qwen/Qwen4-35B-A3B","reasoning_effort":"none","messages":[{"role":"user","content":"Reply with OK"}]}'
   ```

5. Score it on the eval set before connecting it:

   ```bash
   LLM_BASE_URL=... LLM_MODEL=Qwen/Qwen4-35B-A3B LLM_API_KEY=... \
     LLM_REASONING_EFFORT=none python scripts/eval_llm.py
   ```

   25 cases: hires, price changes, monthly vs annual growth, loans, tax,
   equipment, runway, off-topic and injection prompts. Failures print what the
   model produced. Tune `llm/prompt.py` or try another Model API model until
   it passes. `LLM_REASONING_EFFORT=none` turns thinking off so the JSON
   answer is not billed as reasoning tokens.

6. In Render, set on **both** `forecast-api` and `forecast-worker`:

   | variable | value |
   |---|---|
   | `LLM_BASE_URL` | the Model API URL + `/v1` |
   | `LLM_MODEL` | `Qwen/Qwen4-35B-A3B` |
   | `LLM_API_KEY` | `<token id>.<token secret>` |
   | `LLM_REASONING_EFFORT` | `none` |

   Both services redeploy. Leave `LLM_GUIDED` unset (`json_schema` is right for
   Model APIs and current vLLM; `guided_json` was removed in vLLM 0.12).

A self-hosted GPU (`deploy/modal_vllm.py`) is still in the repo if you later
need dedicated capacity. That path bills GPU time and has a cold start after
idle.

**Check**: the full smoke test, including `/query`:

```bash
python scripts/smoke_test.py --url https://forecast-api.onrender.com --key "$API_KEY"
```

The `query` line prints how the prompt was read and the summary. A Model API
answers without a GPU cold start. If you use a self-hosted GPU that was idle,
the job waits up to `LLM_TIMEOUT_SECONDS` (default 180s) and then fails with
"still unavailable".

## 3. The frontend

- **Call the API from your frontend's backend, never from the browser.**
- **Give each app its own key, never the admin key.** For one company's Pilot
  app on Fly: create the company's tenant, then a tenant key for it, and store
  it as a Fly secret on that app:

  ```bash
  curl -X POST "$API/admin/keys" -H "Authorization: Bearer $API_KEY" \
       -H 'content-type: application/json' \
       -d '{"name": "Pilot: Acme on Fly", "kind": "tenant", "tenant_id": "<acme tenant id>"}'
  ```

  The response holds the key once. A shared app serving many companies gets
  one `service` key instead. Revoke with `DELETE /admin/keys/{id}`.
- Flow: `POST /tenants` once per customer, `POST /tenants/{id}/actuals/upload`
  for their CSV(s), then either `POST /tenants/{id}/forecasts` (waits) or the
  job endpoints (`/forecast-jobs`, `/scenario-jobs`, `/query`) and poll
  `GET /tenants/{id}/jobs/{job_id}` every 1-2 s until `done` or `failed`.
- `/query` results include `interpretation`; show it so users can check how
  their question was read.
- Interactive docs for every endpoint: `https://forecast-api.onrender.com/docs`.

## Costs while testing

- Render: web service, worker and Valkey are each billed monthly while they exist.
- Modal Model API: billed per token, and only when a question is asked. An
  idle endpoint costs nothing.

## When something fails

| smoke test says | likely cause |
|---|---|
| `health` can't connect | wrong URL, or `forecast-api` still deploying |
| `auth`: request without a key wasn't rejected | `API_KEY` not set on `forecast-api` (the API is open) |
| 401 on `tenant + upload` | wrong `--key` |
| `forecast job` still `queued` | `forecast-worker` not running, or its `REDIS_URL` differs from the API's |
| `forecast job` still `running` | worker crashed mid-job; check its logs |
| `query` SKIP | `LLM_BASE_URL` / `LLM_MODEL` not set on `forecast-api` |
| `query` fails "still unavailable" | the Model API is down, or a self-hosted GPU cold start ran past `LLM_TIMEOUT_SECONDS` |
| `query` fails "rejected the request (401)" | `LLM_API_KEY` is not `<token id>.<token secret>`, or the token is not allowed on the environment |
| `query` fails "rejected the request (404)" | `LLM_BASE_URL` missing `/v1`, or `LLM_MODEL` isn't the model the endpoint serves |

## Before real customer data

See **Data retention** in `docs/ARCHITECTURE.md`: `/query` currently stores
prompts, and there's no name-stripping, purge or audit log yet.
