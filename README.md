# llmops-t-mostafid

Your repository for the LLMOps course on Databricks. Everything you need in
the course workspace was provisioned for you before you got this repo, and every id is already in
`project_config.yml`: you configure nothing.

## Join the course Discord

Join the course's Discord server with this invite link:
[https://discord.gg/V4XRYcBFDE](https://discord.gg/V4XRYcBFDE). Join under the
Discord username you wrote in the intake form: the course channels open automatically for members
on the student list.

## What was provisioned for you

| What | Value |
|---|---|
| Workspace, where you sign in | [https://dbc-e81ca4d2-f6bd.cloud.databricks.com](https://dbc-e81ca4d2-f6bd.cloud.databricks.com) |
| Your schema in development, which you manage | `llmops_dev.t_mostafid` |
| Your schema in acceptance, which you read | `llmops_acc.t_mostafid` |
| Your schema in production, which you read | `llmops_prd.t_mostafid` |
| Suggested volume name (create during the course) | `arxiv_files`, such as `llmops_dev.t_mostafid.arxiv_files` |
| SQL warehouse id | `2a20a01bf01be73f` |
| Usage policy id | `8029c297-257c-3909-ba40-79eac5a492aa` |
| MLflow experiments | Dev: `/llmops/t-mostafid-dev`; acc: `/llmops/t-mostafid-acc`; prd: `/llmops/t-mostafid-prd` |
| Chat model service | `course_ops.gateway.chat` |
| Embedding serving endpoint | `databricks-gte-large-en` |
| Embedding model service | `course_ops.gateway.embed` |

## Models: which name each call takes

`llm_endpoint` and `embedding_service` name model services of the course's AI Gateway, with a
monthly budget per student. Chat routes to GPT-OSS-120B; embeddings route to GTE Large. Call them
through the gateway with the `databricks-openai` package:

```python
from databricks_openai import DatabricksOpenAI

client = DatabricksOpenAI(use_ai_gateway=True)
client.chat.completions.create(
    model="course_ops.gateway.chat",
    messages=[...],
    reasoning_effort="low",
    max_tokens=1024,
)
client.embeddings.create(model="course_ops.gateway.embed", input="A paper abstract")
```

The `databricks-openai` package is not included in this repo’s dependencies. The same APIs
are available through the installed `openai` client with the workspace base URL
`/ai-gateway/mlflow/v1` and Databricks authentication.

`embedding_endpoint` names the serving endpoint of the same GTE Large model, so its vectors match
the gateway's. Pass it wherever Databricks asks for a serving endpoint: to `ai_query` in SQL, as
an AI Search index's `embedding_model_endpoint_name`, and to `DatabricksServingEndpoint` among
an agent's resources. For example, in a notebook:

```python
spark.sql("SELECT ai_query('databricks-gte-large-en', text) AS embedding FROM chunks")
```

Neither name works in the other's place: the gateway client refuses the serving endpoint, and
`ai_query` refuses the model service.

## Lakebase

The `lakebase_instance` value in `project_config.yml` identifies your Lakebase project.
All three environments share it; your Unity Catalog schemas remain separate.
Onboarding does not create an application database or install pgvector. Create the database
and extensions you need during the course. A Vector Search endpoint is not provisioned.

For a dedicated student project, you and your three deployment service principals have project
management access and OAuth Postgres roles with database administration privileges. The project
carries your usage policy and student cost tag. Its initial compute range is 0.5–2 CU, with
suspension after five idle minutes. Creating extra branches or computes can increase its cost.

## What is in the repo

- `src/arxiv_curator/`: starts with `config.py`, which loads `project_config.yml`.
  Add the other course modules as you work through the lectures.
- `lecture_1/`, `lecture_2/` and so on, when you add them: copy a lecture's folder from the course
  code as it is, to the root of this repo, where its notebooks find `project_config.yml` one level up.
  Commit it with the hooks installed (below): the first commit stops once, after the hooks have
  formatted the notebooks and fixed what ruff can, and goes through when you add their changes and
  commit again. Ruff rules are configured in `pyproject.toml`.
- `databricks.yml` and `resources/`: the bundle, with three targets, `dev` (your sandbox, in
  development mode, the default), `acc` and `prd`. It builds the package as a wheel with `uv build`
  and deploys the `hello` job, named after its target (`job-hello-t-mostafid-dev`,
  `-acc`, `-prd`), one serverless notebook task that installs the wheel and writes one row to the
  `hello` table of your schema in the target's catalog, such as
  `llmops_dev.t_mostafid.hello`. The course's onboarding
  does not deploy these jobs yet. Deployment workflows are introduced in a later lecture.
- `pyproject.toml` and `version.txt`: the package and its version, bumped as the lectures ask.
- `tests/`: your tests; `test_config.py` checks that `project_config.yml` loads.
- `.github/workflows/ci.yml`: on every pull request and push to `main`, installs the package with
  uv and runs the pre-commit hooks and the tests.
- `.github/CODEOWNERS`: who reviews a pull request to `main`, which needs one approving review.

## Getting started

```bash
uv sync --extra dev
uvx pre-commit install
databricks bundle validate -t dev
```

Each environment logs to its own MLflow experiment and UC trace tables in its matching catalog. You can manage the dev experiment and write dev traces; acc and prd are read-only for you. Each deploy service principal manages its own environment’s experiment and writes to that environment’s schema.

# Usecase: Funding Scout for Traffic Monitoring & Disaster Management

An LLMOps project on Databricks: an AI agent that helps researchers in
**traffic monitoring and disaster management** find and evaluate relevant
funding calls from **Horizon Europe** and **ESA**.

## Problem and users

Researchers working with satellite, aerial and drone imagery (PhD students,
postdocs, research groups, small EO startups) need funding, but calls are
spread across several portals, are long, and have different deadlines,
budgets and eligibility rules. Finding the few calls that fit a specific
topic, such as flood mapping or traffic flow estimation, takes hours.

## What it does

- **Collect:** a Databricks job loads funding calls into a Delta table.
- **Search:** the agent finds the calls that match the user's research.
- **Explain:** for each call, it gives the deadline, budget and why it fits.
- **Evaluate and monitor:** the agent is traced and evaluated with MLflow.

## Example questions

- Which open calls fit drone-based traffic monitoring?
- Are there Horizon Europe calls on flood or wildfire early warning with satellite data?
- Which calls close in the next 3 months?
- What is the budget and eligibility for call X?

## Data sources

| Source | What it provides |
|---|---|
| EU Funding & Tenders Portal | Horizon Europe topics on disaster resilience, mobility and space |
| ESA | Earth Observation funding opportunities |

Start small: about 30–80 calls.

## Data contract

| Column | Description |
|---|---|
| call_id | Unique id of the call |
| source | `horizon_europe` or `esa` |
| title | Title of the call |
| programme | Programme or cluster |
| description | Call text |
| deadline | Submission deadline |
| budget | Budget, when available |
| url | Link to the original call |
| ingested_at | When the call was collected |

## Architecture

```
Funding portals (Horizon Europe, ESA)
        │
        ▼
Ingestion job ──► Delta table in llmops_dev.t_mostafid
        │
        ▼
Embeddings (course_ops.gateway.embed) ──► Lakebase pgvector
        │
        ▼
Agent (course_ops.gateway.chat) + tools: search calls, call details, deadline check
        │
        ▼
MLflow tracing, evaluation and monitoring


## Lecture 2: Retrieval foundation

| Notebook | What it does |
|---|---|
| `notebooks/funding_calls_ingestion.py` | Now also fetches the full call text (topic details endpoint): 89/89 calls |
| `notebooks/2.2_funding_call_chunks.py` | Sentence-based chunks → `funding_call_chunks` (446 chunks, Change Data Feed on) |
| `notebooks/2.3_chunking_strategies.py` | Compares fixed-size (500/1000/2000), sentence and section chunking |
| `notebooks/2.4_embeddings.py` | Adds 1024-dim embeddings with `ai_query` (GTE Large) |
| `notebooks/2.5_synced_table.py` | Lakebase synced table + semantic, filtered and hybrid search with pgvector |

Helper: `src/arxiv_curator/vector_search.py` (adapted from the course's Lakebase pgvector manager).



## Lecture 3: Agent with tools and memory

### Orchestration

```
User question + session_id
   │
   ▼
[code]  load conversation history from Lakebase (session_messages)
   │
   ▼
[code]  messages = system prompt + history + question
   │
   ▼
┌─► [model] answer directly, or ask for one or more tools?
│      │ tool call
│      ▼
│   [code] run the tool, add the result to messages
└──────┘  (max 5 rounds; in the last round no tools are offered)
   │ final answer
   ▼
[code]  save question + final answer to Lakebase
```

| Code decides (always, reliable) | Model decides (flexible) |
|---|---|
| Load history at the start, save question + answer at the end | Whether a tool is needed |
| `search_calls` returns only available calls (future deadline) | Which tool to call |
| `search_calls` drops matches below score 0.6 | The search query (it rewrites the user's words) |
| One result per call (best chunk per call) | How many results to ask for |
| Plain availability wording instead of the raw EU status | When it has enough information |
| Max 5 rounds; last round without tools → always an answer | How to explain why a call fits |

### Tools

| Tool | Source | Use |
|---|---|---|
| `search_calls(query, num_results)` | Own function, Lakebase pgvector | Which calls fit a research topic (meaning) |
| `get_call_details(call_id)` | Own function, Lakebase SQL | Deadline, status, link and text of one call |
| `query_space_…` / `poll_response_…` | Genie space via managed MCP | Table questions: counts, sorting by deadline |

The Genie space (`resources/genie_space.yml`) is deployed with the bundle and covers `funding_calls`
with column descriptions, instructions and example SQL.

### Memory

- Lakebase table `session_messages` (one row per message, stored as JSONB, grouped by `session_id`).
- Only the question and the final answer are saved, not tool calls/results: the history is re-sent on
  every turn, so this keeps it short and cheap.

### Observations

- Data mattered more than the search: adding road-traffic search terms to the ingestion (89 → 135
  calls) made CCAM/ITS calls appear; aerial/drone traffic estimation still has no strong match.
- The model picks tools well (search vs. details vs. Genie) and recovered from a mistyped call id
  thanks to a clean tool error message.
- "Open" meant two things (can still apply vs. EU status "open"), which made the agent re-search up
  to 7 times. Plain wording in the tool output, a prompt rule and a loop cap reduced it to 3 calls;
  it still prefers already-open calls over more relevant forthcoming ones → to measure in lecture 4.
- Answers vary between runs with the same prompt; rules that must always hold were moved into code.
- The course's `create_mcp_tools` was `async` but calls a synchronous client that starts its own
  event loop; it was made a normal function.


## Lecture 4: Tracing and evaluation

### Tracing
- The agent moved into the package: `src/arxiv_curator/funding_agent.py` (`FundingAgent`, a
  `ResponsesAgent` adapted from the course's `ArxivAgent`).
- Spans: `predict` (AGENT) → `memory_load` → `llm_call` (LLM) / `execute_tool` (TOOL) → `memory_save`.
- Trace tags: `agent_version`, `git_sha`, `model_version`, `deployment_name`; metadata: `mlflow.trace.session`.
- Destination: dev experiment `/llmops/t-mostafid-dev`, traces in UC (`llmops_dev.t_mostafid.llmops_*`).
- `notebooks/4.1_tracing.py` sends one traced request; `scripts/show_trace.py` prints a trace's spans.

### Evaluation (`notebooks/4.3_evaluation.py`)
- Reviewed dataset: 7 questions (road traffic, CCAM, disaster, flood, a "no match" case, a details question).
- Code checks: `non_empty_answer`, `only_known_call_ids` (no invented calls), `mentions_expected_call`.
- Domain judge `funding_recommendation_quality`: relevant calls only, deadline + link, never calls an
  available call "closed", honest when nothing fits.
- Result: all 3 code checks 1.0 (7/7). Judge pass/fail per question is in the evaluation run.

### Failure investigated
- Trace `c08ea6ad…b951`: the agent returned an **empty answer**. The trace showed 4 LLM calls: a
  mistyped call id (`D4-04` instead of `D6-04`) cost one round, so the last call ran without tools and
  without an instruction, and the model returned `""`.
- Fix: in the last round, add "Write your final answer now". Fixed trace: `674f5d94…2654`.
- Regression case: the same question is the first item of the evaluation dataset, with the
  `non_empty_answer` check.

### Intended trace permissions
- Traces contain user questions (possibly unpublished research ideas) and the user's identity, so
  they are not shared publicly.
- dev: me (manage). acc/prd: the deploy service principal writes traces; course teachers/owner read.
- The example traces above are sanitized (no user email, no session id beyond this test).

### Issues
- The SQL warehouse needed for UC trace tables did not start, so the evaluation ran in a personal
  experiment (`/Users/…/funding-scout-eval`) without UC trace storage.



## Lecture 5: Deployment

### App
- Databricks App `agent-funding-scout-<target>` (`resources/agent_app.yml`), server code in
  `src/agent_server/` (adapted from the course; runs `FundingAgent` via MLflow AgentServer).
- `scripts/call_app.py` calls the app's `/invocations` endpoint with my OAuth login.
- Evidence: HTTP 200, answer with both CCAM calls, deadlines and links (screenshot in the PR).
- The app is stopped after testing (`databricks apps stop agent-funding-scout-dev`).

### Permissions
- The app logs in as its own identity and reads two UC secrets (`databricks_client_id`,
  `databricks_client_secret`); it then works as the runtime service principal.
- `scripts/grant_app_permissions.py`: app identity → `READ_SECRET` on the two secrets only;
  runtime principal → `SELECT`/`MODIFY` on the `llmops_*` trace tables.
- Genie space: runtime principal → `CAN_RUN` (declared in `resources/genie_space.yml`).

### Bundle
- Values in `databricks.yml` variables instead of hard-coded ids; per-target catalog and runtime
  service principal; `git_sha`/`branch` set by CD and shown as trace tags.
- `resources/initialize_data.yml`: the ingestion job runs on every deploy, so `funding_calls`
  exists before the Genie space is created (new environments start empty).

### CI/CD
- CI (`ci.yml`): pre-commit + pytest on every PR and push to main.
- CD (`cd.yml` + `deploy-environment.yml`): GitHub OIDC (no stored password), deploy to acc, then
  prd. prd only accepts `main` and needs my approval (GitHub environment protection rules).
- Tested: acc deployed successfully as the acc service principal; prd was correctly rejected from
  a feature branch.

### Issues
- The app crashed at first: the runtime principal had no access to the Genie space (found in the
  app logs) → permission added in the bundle.
- First acc deploy failed: `funding_calls` did not exist in acc → ingestion now runs on deploy.
- Needed `databricks-sdk` 0.166 and CLI ≥ 1.24 (`depends_on`, UC secrets `include_value`).
- Follow-up: start the app in acc/prd from CD (needs the permission grants there too).
