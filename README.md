# CI/CD Agent

The last agent in the pipeline. It takes the approved version of the client's application and gets it
built, verified, deployed and live on the hosting platform the client chose, then leaves the client a
plain-language summary and a PDF report. It talks only to the Orchestrator.

- **Autonomous (system prompt v2):** no fixed checklist. A *brain* looks at the situation, writes a short plan,
  picks the next tool, reads the result and decides again, until the goal is reached or it must stop and ask.
  The prompt is kept verbatim in `cicd_agent/system_prompt.txt`.
- **Brain:** Claude (`ANTHROPIC_API_KEY`, default model `claude-sonnet-5-5`) or Groq (`GROQ_API_KEY`, default
  `llama-3.3-70b-versatile`) through LangChain tool calling. With no key, a built-in rule planner runs the same
  tools (good for demos and tests). Choose with `CICD_LLM=auto|claude|groq|rules`.
- **Safety layer:** the hard limits live inside the tools (`cicd_agent/agent/tools.py`), so they hold whichever
  brain is deciding. A refused call is logged and the brain has to choose differently.
- **Hosting:** chosen from the client's settings: `docker`, `azure`, `aws`, `gcp`, `mock`.
- **Transport:** HTTP. The Orchestrator posts tasks and answers; the agent posts messages back.

## Quick start

```bash
pip install -r requirements.txt

# 1. a local repo with v1 tagged (what the Coding/Testing/Security agents leave behind)
sh examples/make_sample_repo.sh /tmp/proj_123_repo

# 2. start the agent and the mock orchestrator
export ORCHESTRATOR_URL=http://localhost:8100 CICD_AGENT_URL=http://localhost:8200 CICD_API_TOKEN=change-me
uvicorn cicd_agent.api:app --port 8200 &
uvicorn mock_orchestrator.server:app --port 8100 &

# 3. send a task (the mock orchestrator auto-approves; set MOCK_ORCH_MODE=manual to approve by hand)
curl -X POST localhost:8100/dispatch -H 'content-type: application/json' -d '{
  "project_id": "proj_123", "version": "v1",
  "config_ref": "examples/config.docker.json", "repo_path": "/tmp/proj_123_repo"}'

curl localhost:8100/messages         # what the Orchestrator received
curl localhost:8200/analytics        # dashboard numbers
```

Tests: `python -m pytest tests` (59 tests: every flowchart branch, plus auth, delivery, restart and locking). On Windows the 3 fake-cloud-CLI tests are skipped, because the fake CLIs are shell scripts.

## How it fits the platform

```
Orchestrator --POST /tasks {project_id, version, config_ref, repo_path}--> CI/CD agent
CI/CD agent  --POST {ORCHESTRATOR_URL}/messages  (notification | question | approval_request | result | error)
Orchestrator --POST /answers {reply_to: message_id, answer: "approve" | "reject" | {...}}--> CI/CD agent
```

A `question` or `approval_request` waits for `/answers` until `approval_timeout_s` runs out.
If the timeout passes, the agent stops and reports. It never assumes approval.

**Every message** carries `run_id` (one execution of a task) and, if the Orchestrator sent one, its own
`task_id`. `POST /tasks` returns the `run_id` straight away.

### Communication safeguards

| Risk | What the agent does |
|---|---|
| Someone else sends a task or approves a deploy | `POST /tasks` and `POST /answers` need `Authorization: Bearer <CICD_API_TOKEN>` (constant-time check). Without the token: 401. The agent sends `ORCHESTRATOR_TOKEN` (default: the same secret) on its own messages. With no token set, auth is off and `/health` says `"auth": "off (dev only)"`. |
| Orchestrator is down or returns an error | Each message is retried (1, 2, 4, 8 s). If it still fails, it goes to a persistent outbox (`outbox.db`), which is re-sent every `CICD_OUTBOX_FLUSH` seconds in the original order. Later messages queue behind it. A failed send never crashes the run, and a queued approval can still be answered once it is delivered. |
| Agent restarts mid-run | On start-up, every run still marked `running` is marked failed. The Orchestrator gets an `error` with that `run_id`, the stage it stopped at, any resources it had created, and `needs: orchestrator_resend_task`. Pending approvals for it are void (`/answers` returns 404). |
| Unexpected crash inside a step | The run is marked failed and an `error` with the `run_id` and stage is sent. A run never stays "running" silently. |
| Two tasks for the same project | Only one run per project at a time. A second task gets 409 `project_busy`, with the run that is in progress. |


## How a run works

The brain decides the order; this is the usual path for a full-stack or API app (a static site or a
staging-only client skips steps, and the plan says which and why):

| Tool | What it does | Hard limit enforced inside |
|---|---|---|
| `inspect_task` | Checks the task, loads the client's settings, looks at earlier runs | — |
| `get_code` | Internal tagged repo, or the client's Git repo: access check, then the exact commit is pinned | token only via the secrets manager |
| `analyze_code` | App type, stack, start command, port, database, env settings, existing Dockerfile/pipeline; secrets by severity (never values); instruction-like text | repo text is data |
| `present_findings` | "Here is what I found" to the client, asks to confirm (client repos) | no build before confirmation |
| `write_plan` | 1–2 sentence plan + skipped steps, sent to the Orchestrator | — |
| `prepare_deploy_files` / `edit_deploy_file` | Writes or fixes `deploy/` files (reuses the repo's Dockerfile when there is one) | nothing outside `deploy/` |
| `run_build` · `run_lint` · `run_tests` | In the sandbox; tests run in full with coverage | GitHub code only in the Docker sandbox; same failing action at most twice; build retry limit |
| `diagnose_failure` | CI/CD-file cause → fix it; app-code cause → back to the Coding Agent | — |
| `check_reports` | Security + Testing reports against the client's `block_on` rule | the rule cannot be lowered |
| `push_deploy_branch` | Commits `deploy/` on `cicd/<version>`; pushes it to the client's repo when the token can write | never main / default / protected branches |
| `ask_setting` | One missing setting at a time, with a recommended default; container storage asked after CI passes | — |
| `estimate_cost` → `request_approval` → `provision` | Cost + resources first; approval if the settings require it | needs CI passed, cost shown, within budget |
| `build_image` | Built once, stored in the **staging** repository, tagged version + commit | needs storage chosen |
| `deploy_staging` → `check_health` | Health + key pages (+ soak time) | approval first when `auto_deploy` is off |
| `recommend_go_no_go` | Go / no-go with reasoning (tests, coverage, findings, exposed secrets, staging health) | — |
| `request_production_signoff` | Staging URL, what was tested, findings, version, cost, rollback plan, recommendation | **always required**; only listed approvers count |
| `promote_image` → `deploy_production` → `check_health` | Copies the exact staging image to the **production** repository (no rebuild); old version serves until the new one is healthy; auto-rollback | only after sign-off for that exact image |
| `rollback` | Back to the previous revision of a deployment this run made | — |
| `finish` | Writes the PDF report and sends ONE final message (outcome, version, environment, live URL, report link, follow-ups, what went wrong) | — |

Every tool call takes a `reason`. Each call is logged as a `decision` event (what it saw, what it chose, the
result), which the dashboard shows as the reasoning timeline and the PDF prints in section 5. Run limits:
`CICD_MAX_TOOL_CALLS` (80) and `CICD_MAX_RUN_MINUTES` (90). No tool can delete resources, images or data.

### PDF report

`GET /runs/{run_id}/report.pdf`, generated at the end of every run (success, failure or safe stop) from the
redacted event log: 1 summary · 2 settings · 3 code source and commit · 4 tests, coverage, security findings ·
5 timeline with reasoning · 6 deployment details and image repositories · 7 retries, failures, rollbacks ·
8 approvals (who, when) · 9 cost · 10 next steps, then a separate technical section.

## Client config (`config_ref`)

```json
{
  "project_id": "proj_123",
  "hosting": {"provider": "azure", "region": "centralindia", "service": "container_apps",
              "environments": ["staging", "production"], "credentials_ref": "env:CICD_PROJ_123",
              "health_path": "/health", "smoke_paths": ["/", "/hello"]},
  "ci": {"lint": true, "unit_tests": true, "security_scan_check": true, "min_coverage": 70, "block_on": "high"},
  "cd": {"auto_deploy": false, "strategy": "revision_based", "auto_rollback": true, "scaling": {"min": 1, "max": 3}},
  "approvals": ["before_provision", "before_production_deploy"],
  "notifications": "milestones",
  "max_build_retries": 3,
  "budget_limit": 50,
  "approval_timeout_s": 1800,
  "approvers": ["lead@client.com"],
  "storage": {"mode": "platform", "staging_retention_days": 14},
  "soak_minutes": 10
}
```

- `block_on` values: `any` (any finding or failed test), `high` (high/critical findings or failed tests), `never` (warn only).
- `notifications` values: `all`, `milestones`, `failures`.
- `approvers`: who may approve (`[]` = anyone the Orchestrator verifies). Left out, the agent asks.
- `storage`: where images live (`platform` or `own` registries) and how long staging images are kept. Left out,
  the agent asks after CI passes. Production images are kept for rollback and never deleted by the agent.

### Client Git repository

Register with `{"source": "github", "repo": "owner/name", "branch": "main", "credentials_ref": "env:ACME_GH"}`.
The token sits in the secrets manager as `ACME_GH_TOKEN`; the agent never sees it in chat or prints it.
Read access is enough to build. With write access (restrict it to non-main branches), the agent pushes its
deploy files to `cicd/<version>` in the client's repository.

## Credentials (secrets manager)

The LLM and the messages only ever see `credentials_ref`. The tool layer resolves it:

- `env:CICD_PROJ_123` reads `CICD_PROJ_123_<NAME>` environment variables.
- `file:/vault.json#proj_123` reads a JSON vault entry.
- To use Azure Key Vault, AWS Secrets Manager or HashiCorp Vault, add a resolver in `cicd_agent/secrets.py`.

| Provider | Keys | Minimum permissions |
|---|---|---|
| azure | `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` | Contributor + RBAC Administrator on the project resource group |
| aws | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | ECR, App Runner, iam:PassRole for one role |
| gcp | `GCP_PROJECT`, `GCP_SA_KEY_JSON` | Cloud Run Admin, Artifact Registry Writer, Service Account User |
| docker | optional `DOCKER_REGISTRY` | access to the Docker host |

App environment variables (listed in `deploy/.env.template`) are stored as `APP_ENV_<NAME>`. Every
credential value is masked in logs, events and messages.

## Settings (environment)

| Variable | Default | |
|---|---|---|
| `ORCHESTRATOR_URL` | `http://localhost:8100` | where messages go |
| `CICD_DATA_DIR` | `./.cicd_data` | events DB, workspaces, logs (project storage) |
| `CICD_SANDBOX` | `docker` | `docker` = builds run in throwaway containers. `local` = dev machines without Docker |
| `CICD_LLM` | `auto` | `claude` if `ANTHROPIC_API_KEY` is set, else `groq` if `GROQ_API_KEY`, else `rules` |
| `CICD_CLAUDE_MODEL` / `CICD_GROQ_MODEL` | `claude-sonnet-5-5` / `llama-3.3-70b-versatile` | |
| `CICD_MAX_TOOL_CALLS` / `CICD_MAX_RUN_MINUTES` | 80 / 90 | run limits |
| `CICD_AGENT_URL` | `http://localhost:8200` | used for the report download link in the final message |
| `CICD_LLM_MODEL` | none | optional extra model for CI failure diagnosis |
| `CICD_API_TOKEN` | empty | shared secret required on `/tasks` and `/answers` (set it outside dev) |
| `ORCHESTRATOR_TOKEN` | = `CICD_API_TOKEN` | sent to the Orchestrator on every message |
| `CICD_OUTBOX_FLUSH` | 10 s | how often undelivered messages are re-sent |
| `CICD_HEALTH_RETRIES` / `CICD_HEALTH_INTERVAL` | 10 / 3s | health check polling |

## Dashboard (`dashboard/index.html`)

Open it at `http://localhost:8200/dashboard` (served by the agent). To open the file from disk instead, use
`dashboard/index.html?agent=http://host:8200&orch=http://host:8100`.

- **Left rail:** each icon jumps to a section: overview, how it works, pipeline steps, analytics,
  deployments, activity log, configuration. It also shows or hides the chat and switches dark/light. A dot on
  the chat icon means something is waiting for you.
- **Messages (left panel):** one collapsible block per run, with the agent's messages, errors (why, what to
  do, log links) and approval cards with **Approve / Reject**. The box at the bottom answers questions from
  the pipeline data ("What's live?", "Why did the last run fail?", "Latest logs"), and "approve" or "reject"
  answers the waiting approval. If the Orchestrator's message log is empty, it shows the agent's own events.
- **Stage bar:** Prepare → Build & test → Staging → Production, with a **Sign off vN** button when a
  production approval is waiting. Clicking a stage highlights its steps.
- **Sections:**
  - **How it works:** the Archify flow diagram (`dashboard/flow.html`, source in
    `docs/flow/cicd-agent.workflow.json`). It shows which step the selected run is at.
  - **Pipeline steps:** all steps numbered like the diagram.
  - Analytics, Deployments, Security check, Configuration, Permissions and Activity log.
- **Approvals:** in live mode, Approve / Sign off post to the Orchestrator (`POST /answer/{message_id}`). The
  approver name comes from `?user=` (default "dashboard user").
- **Snapshot mode:** when the agent can't be reached, the dashboard shows `dashboard/demo-data.js`, a
  snapshot of a real run. Approvals there are previewed on the page only.

### Chat panel (Claude)

The **Messages** panel on the left of the dashboard answers questions about the pipeline ("What's live?",
"Why did the last run fail?", "Latest logs") with Claude. `POST /chat {question, project_id, history}` gathers the
project's runs, the events of the last 3 runs, analytics, waiting approvals and the log tail of the latest failed
run, passes them through the same redaction as the event log, and asks Claude to answer from that data only.

- Turn it on: set `ANTHROPIC_API_KEY` and/or a fallback key on the agent and restart it. Fallback: Gemini when
  `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set, else Groq when `GROQ_API_KEY` is set (`CICD_CHAT_FALLBACK=gemini|groq`
  forces one). With Claude and a fallback, Claude answers first and the fallback answers when Claude cannot (no
  credits, bad key, rate limit, outage); the chat says when that happened. A Claude refusal is final and is not
  re-asked on the fallback. With only a fallback key, it answers everything. With no key the panel says chat is off
  and `/chat` returns 503. There is no rule-based fallback.
- Gemini: `CICD_CHAT_GEMINI_MODEL` (default `gemini-3.5-flash-lite`, ~1 s answers; `gemini-3.5-flash` was 10-40 s) and
  `CICD_CHAT_GEMINI_CONTEXT` (default 40000 characters of pipeline data).
- Groq: `CICD_CHAT_GROQ_MODEL` (default `CICD_GROQ_MODEL`, i.e. `llama-3.3-70b-versatile`) and
  `CICD_CHAT_GROQ_CONTEXT` (default 16000 characters of pipeline data, sized for Groq's free-tier token limits).
- `CICD_CHAT_MODEL` (default `claude-opus-5-5`), `CICD_CHAT_EFFORT` (default `low`), `CICD_CHAT_RATE_PER_MIN` (default 20),
  `CICD_CHAT_DAILY_LIMIT` (default 300). Server-side refusal fallback (`fallbacks: "default"`) is on.
- The model cannot act. Typing exactly `approve` or `reject` answers the item shown in the chat's "waiting"
  banner through the Orchestrator, the same as the buttons (production go-live asks for confirmation first);
  that text is never sent to Claude. Links in answers are not clickable.
- `/chat` spends the API key, so it only accepts: the `CICD_API_TOKEN` bearer token, or requests from the agent's
  own machine that are not cross-site (no `Origin`, the agent's own origin, or one in `CICD_CHAT_ORIGINS`).
  `CICD_CHAT_ALLOW_REMOTE=1` lets other machines call it, but then only with the token. A tunnel or reverse proxy
  on the same machine makes remote callers look local, so set `CICD_API_TOKEN` and `CICD_CHAT_ALLOW_REMOTE=1` before
  exposing the agent through one. The chat works on `/dashboard` (served by the agent); the dashboard opened from
  disk (`file://`) sends `Origin: null` and is refused.

To redraw the flow after changing it, edit the JSON and run Archify's
`node bin/archify.mjs finalize workflow docs/flow/cicd-agent.workflow.json docs/flow/cicd-agent-flow.html --quality showcase`,
then copy the result to `dashboard/flow.html`.

## API for the dashboard

`GET /runs`, `/runs/{run_id}` (with events), `/events`, `/analytics`, `/logs/{project}/{ref}`,
`/architecture` (tools, permissions, workflow, providers), `/config?project_id=`, `/dashboard`, `/system-prompt`, `/stream` (live events, SSE), `/pending`.

`/analytics` returns:
- pipeline runs (total, passed, failed, success rate)
- code pulls
- deployments per environment
- retries
- approvals: requested, approved and rejected, with average response time
- rollbacks, with reasons
- health checks
- build-duration trend
- runs per day
- change failure rate

## Requirement checklist (system prompt v2)

| Prompt section | Where |
|---|---|
| §1 goal, safe stop over risky success | `agent/brains.py` (stops with `finish(outcome="stopped")`), `agent/tools.py:finish` |
| §2 autonomous loop, plan, adapt, skip with reasons, reasoning record | `agent/brains.py` (LLMBrain / RuleBrain), `write_plan`, `decision` events |
| §3 hard limits + run limits | `agent/tools.py:SafetyLayer` (approvals, budget, deploy/ only, branches, tests, limits, repeat rule, untrusted data) |
| §4 communication, one status sentence | `messages.py`, `status_line` on every message |
| §5 two code sources, access check, findings, confirm, pin commit | `get_code`, `analyze_code`, `present_findings`, `projects.py:check_access/push_branch`, `agent/findings.py` |
| §6 settings one at a time, defaults, cost first | `config.py:missing_required`, `ask_setting`, `estimate_cost` |
| §7 container storage | deployers' `push_image` (staging repo), `promote_image`, `storage_info`, retention (ACR purge task, ECR lifecycle, Artifact Registry cleanup) |
| §8 situations | `tests/test_workflow.py` has one test per situation |
| §9 events | `events.py` (`EVENT_ACTIONS`, enforced) |
| §10 PDF report | `agent/pdf.py`, `GET /runs/{id}/report.pdf` |
| §11–13 talking to the client, when to stop, final message | `present_findings`, `ask_*`, `finish` |

## What was verified

- 82 automated tests: every situation end-to-end with the rule brain on the mock provider; safety refusals
  (production without sign-off, approval for a different image, provision before CI/cost/approval, edits
  outside `deploy/`, pushes to main, tool-call limit, repeated failures); the Claude/Groq path with a scripted
  tool-calling model (it first tries to deploy straight to production and is refused); PDF content without
  secret values; pushing the deploy branch to a client remote; Azure/AWS/GCP command sequences incl.
  promotion and retention against fake CLIs.
- Live run with the agent + mock orchestrator (token auth on): eight runs across three projects — success,
  failing unit test, exposed secret + production rejected, production unhealthy → rollback, staging-only
  client, a public GitHub repository stopped safely by the sandbox rule, and one waiting for sign-off. That
  state is the dashboard snapshot (`dashboard/demo-data.js`), PDFs included.
- Claude and Groq models are created and bound to the tools, but no API key was available here, so no live
  LLM run was made.

## Not included yet

Detecting unexpected network access during
builds (§7) would need a network policy on the Docker sandbox. The default sandbox has normal outbound
access so it can install dependencies.
