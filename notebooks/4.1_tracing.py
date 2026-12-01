# Databricks notebook source
"""Lecture 4.1: one traced request through the Funding Scout agent."""

import os
import uuid

import mlflow
from loguru import logger
from mlflow.types.responses import ResponsesAgentRequest

from arxiv_curator.config import get_env, load_config
from arxiv_curator.funding_agent import create_funding_agent

# COMMAND ----------
# Config + trace destination: my dev experiment (its traces go to UC tables llmops_dev.t_mostafid.llmops_*)
if "DATABRICKS_RUNTIME_VERSION" in os.environ:
    from databricks.sdk.runtime import dbutils

    dbutils.widgets.text("env", "dev")
    env = dbutils.widgets.get("env")
else:
    env = get_env()
    mlflow.set_tracking_uri("databricks")

cfg = load_config("../project_config.yml", env)
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
mlflow.set_experiment(cfg.experiment_path)

agent = create_funding_agent(cfg)
logger.info(f"Tools: {list(agent._tools_dict)}")

# COMMAND ----------
# One request with a session id (shown as session metadata on the trace)

session_id = str(uuid.uuid4())
request = ResponsesAgentRequest(
    input=[{"role": "user", "content": "Which open calls fit research on road traffic monitoring with cameras?"}],
    custom_inputs={"session_id": session_id, "request_id": str(uuid.uuid4())},
)
response = agent.predict(request)

items = [item.model_dump() for item in response.output]  # objects -> dictionaries
answer = [item for item in items if item.get("type") == "message"]
logger.info(f"Session: {session_id}")
logger.info(f"Answer: {answer[-1]['content'][0]['text'] if answer else response.output}")
logger.info(f"Trace id: {mlflow.get_last_active_trace_id()}")
