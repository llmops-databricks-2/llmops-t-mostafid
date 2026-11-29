"""MLflow AgentServer handlers for the Funding Scout Databricks App (adapted from the course)."""

import os
from collections.abc import Generator

from agent_server.auth import setup_auth
from arxiv_curator.config import ProjectConfig

# Same order as the course: set the app's credentials BEFORE MLflow and the agent clients start
cfg = ProjectConfig.from_yaml("project_config.yml", env=os.getenv("FUNDING_ENV", "dev"))
setup_auth(cfg)

if os.getenv("GENIE_SPACE_ID"):
    cfg.genie_space_id = os.environ["GENIE_SPACE_ID"]

import mlflow  # noqa: E402
from mlflow.genai.agent_server import invoke, stream  # noqa: E402
from mlflow.types.responses import (  # noqa: E402
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from arxiv_curator.funding_agent import create_funding_agent  # noqa: E402

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(cfg.experiment_path)

agent = create_funding_agent(cfg)


@invoke()
def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle non-streaming Responses API requests."""
    return agent.predict(request)


@stream()
def stream_handler(request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
    """Stream Responses API events from the agent."""
    yield from agent.predict_stream(request)
