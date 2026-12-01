# Databricks notebook source
"""Lecture 4.3 (my use case): evaluate the Funding Scout agent."""

import os
import re
from typing import Literal

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger
from mlflow.genai.judges import make_judge
from mlflow.types.responses import ResponsesAgentRequest

from arxiv_curator.config import get_env, load_config
from arxiv_curator.funding_agent import create_funding_agent
from arxiv_curator.vector_search import LakebasePgVectorManager

# COMMAND ----------
# Setup (same as 4.1)
if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    from databricks.sdk.runtime import dbutils

    dbutils.widgets.text("env", "dev")
    env = dbutils.widgets.get("env")
else:
    env = get_env()
    mlflow.set_tracking_uri("databricks")

cfg = load_config("../project_config.yml", env)
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
# Workaround: the SQL warehouse (needed for UC trace tables) does not start,
# so the evaluation runs in a personal experiment that stores traces without it
user = WorkspaceClient().current_user.me().user_name
mlflow.set_experiment(f"/Users/{user}/funding-scout-eval")
agent = create_funding_agent(cfg)

# All call ids that really exist (for the code check)
pg = LakebasePgVectorManager(config=cfg, workspace=WorkspaceClient())
with pg.connection() as conn:
    KNOWN_CALL_IDS = {row[0] for row in conn.execute(f"SELECT DISTINCT call_id FROM {pg.table_name}").fetchall()}
logger.info(f"Known call ids: {len(KNOWN_CALL_IDS)}")

# COMMAND ----------
# 1. Small reviewed dataset (expected_call_id = a call that SHOULD appear; None = no fixed call)

eval_data = [
    {  # regression case: this question produced an EMPTY answer before the last-round fix
        "inputs": {"question": "Which open calls fit research on road traffic monitoring with cameras?"},
        "expectations": {"expected_call_id": "HORIZON-CL5-2027-06-D6-04"},
    },
    {
        "inputs": {"question": "Which calls fit intelligent transport systems for road safety?"},
        "expectations": {"expected_call_id": "HORIZON-CL5-2027-06-D6-04"},
    },
    {
        "inputs": {"question": "Are there calls on connected and automated mobility (CCAM)?"},
        "expectations": {"expected_call_id": "HORIZON-CL5-2027-06-D6-05"},
    },
    {
        "inputs": {"question": "I build decision support systems for disaster crises using drones. What fits?"},
        "expectations": {"expected_call_id": "HORIZON-CL3-2027-01-DRS-03"},
    },
    {
        "inputs": {"question": "Which calls support flood or water resilience research?"},
        "expectations": {"expected_call_id": "HORIZON-CL6-2027-02-CLIMATE-01-two-stage"},
    },
    {  # no strong match exists: the answer should say so honestly
        "inputs": {"question": "Any calls for traffic flow estimation from drone imagery?"},
        "expectations": {"expected_call_id": ""},
    },
    {
        "inputs": {"question": "What is the deadline and link of HORIZON-CL5-2027-06-D6-04?"},
        "expectations": {"expected_call_id": "HORIZON-CL5-2027-06-D6-04"},
    },
]


def predict_fn(question: str) -> str:
    """Ask the agent one question (no memory) and return the answer text."""
    response = agent.predict(ResponsesAgentRequest(input=[{"role": "user", "content": question}]))
    items = [item.model_dump() for item in response.output]
    messages = [item for item in items if item.get("type") == "message"]
    return messages[-1]["content"][0]["text"] if messages else ""


# COMMAND ----------
# 2. Code checks (plain Python, always the same result for the same answer)

CALL_ID_PATTERN = re.compile(r"\b(?:HORIZON|DIGITAL|NDICI|ERASMUS)-[A-Za-z0-9-]+")


def _call_ids(text: str) -> set[str]:
    text = text.replace("\u2011", "-")  # the model sometimes writes non-breaking hyphens
    return {match.rstrip("-.,)") for match in CALL_ID_PATTERN.findall(text)}


@mlflow.genai.scorer
def non_empty_answer(outputs: str) -> bool:
    """Check that the agent always answers (regression: empty answer in the last loop round)."""
    return bool(outputs and outputs.strip())


@mlflow.genai.scorer
def only_known_call_ids(outputs: str) -> bool:
    """Every call id in the answer must exist in my data (no invented calls)."""
    return _call_ids(outputs) <= KNOWN_CALL_IDS


@mlflow.genai.scorer
def mentions_expected_call(outputs: str, expectations: dict) -> bool:
    """Check that the expected call (if any) appears in the answer."""
    expected = expectations.get("expected_call_id")
    return True if not expected else expected in _call_ids(outputs)


# COMMAND ----------
# 3. Domain judge (LLM) with clear funding-specific rules

funding_judge = make_judge(
    name="funding_recommendation_quality",
    instructions=(
        "You review answers of a funding assistant for researchers in road traffic monitoring "
        "and disaster management.\n"
        "Question: {{ inputs }}\n"
        "Answer: {{ outputs }}\n\n"
        "Return 'pass' only if ALL of these hold:\n"
        "1. Every recommended call is plausibly relevant to the research topic in the question.\n"
        "2. Every recommended call comes with a deadline and a link.\n"
        "3. The answer never calls an open or forthcoming call 'closed' or 'not available'.\n"
        "4. If nothing fits well, the answer says so honestly instead of pushing unrelated calls.\n"
        "Otherwise return 'fail'."
    ),
    feedback_value_type=Literal["pass", "fail"],
)

# COMMAND ----------
# 4. Run the evaluation

results = mlflow.genai.evaluate(
    data=eval_data,
    predict_fn=predict_fn,
    scorers=[non_empty_answer, only_known_call_ids, mentions_expected_call, funding_judge],
)
logger.info(f"Metrics: {results.metrics}")
