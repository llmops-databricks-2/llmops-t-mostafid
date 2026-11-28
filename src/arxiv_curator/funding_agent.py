"""Funding Scout agent: tools, Genie (MCP), Lakebase memory and MLflow tracing.

ResponsesAgent, traced tool/LLM/memory spans, trace tags and session metadata.
Changed for this project:
- tools: search_calls + get_call_details
- create_mcp_tools is a normal function here (no asyncio.run)
- max 7 loop steps; the last LLM call gets no tools, so the agent always answers
- memory saves only the question and the final answer (short, cheap history)
"""

import json
import os
from collections.abc import Generator
from typing import Any
from uuid import uuid4

import backoff
import mlflow
import nest_asyncio
import openai
from databricks.sdk import WorkspaceClient
from loguru import logger
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from openai import OpenAI

from arxiv_curator.auth import get_gateway_token
from arxiv_curator.config import ProjectConfig
from arxiv_curator.mcp import ToolInfo, create_mcp_tools
from arxiv_curator.memory import LakebaseMemory
from arxiv_curator.vector_search import LakebasePgVectorManager

AGENT_VERSION = "funding-agent-v1"  # shown as a trace tag, change it when the agent changes
MIN_SCORE = 0.6  # code-controlled: weaker matches are not returned
MAX_ITER = 7  # odd number: steps alternate LLM / tool, so the last step is always an LLM call

SYSTEM_PROMPT = """You are Funding Scout, an assistant for researchers in road traffic monitoring
and disaster management. You help them find EU funding calls that fit their research.

Rules:
- Use search_calls to find calls by research topic; use get_call_details for facts about one call.
- Use the Genie tool for table questions: counting calls, listing or sorting them by deadline.
- Only recommend calls returned by the tools. Never invent calls, deadlines or links.
- For each recommended call give: title, call_id, deadline, link, and one sentence on why it fits.
- All calls returned by search_calls have a deadline in the future, so the user can apply to them.
  Status "open" = submissions already accepted; "forthcoming" = opens soon, preparation can start now.
- When the user asks for "open" calls, they mean calls they can still apply to: open AND forthcoming.
- If search_calls returns an empty list, say there is no strong match in the current data."""


class FundingAgent(ResponsesAgent):
    """Agent that finds EU funding calls with tools, Genie and Lakebase memory."""

    def __init__(
        self,
        llm_endpoint: str,
        system_prompt: str,
        catalog: str,
        schema: str,
        genie_space_id: str | None = None,
        lakebase_project_id: str | None = None,
        embedding_endpoint: str = "databricks-gte-large-en",
        lakebase_user: str | None = None,
    ) -> None:
        """Initialize the model client, memory and tools."""
        nest_asyncio.apply()

        self.system_prompt = system_prompt
        self.llm_endpoint = llm_endpoint
        self.workspace_client = WorkspaceClient()
        gateway_token = get_gateway_token(self.workspace_client)
        self.model_serving_client = OpenAI(
            api_key=gateway_token,
            base_url=f"{self.workspace_client.config.host.rstrip('/')}/ai-gateway/mlflow/v1",
        )

        # Lakebase memory (same as the course)
        self.memory: LakebaseMemory | None = None
        if lakebase_project_id:
            self.memory = LakebaseMemory(
                project_id=lakebase_project_id,
                workspace=self.workspace_client,
                database_user=lakebase_user,
            )

        tools: list[ToolInfo] = []
        if lakebase_project_id:
            vector_store = LakebasePgVectorManager(
                catalog=catalog,
                schema=schema,
                lakebase_project_id=lakebase_project_id,
                embedding_model=embedding_endpoint,
                workspace=self.workspace_client,
            )

            def search_calls(query: str, num_results: int = 5) -> str:
                """Find available funding calls that match a research topic (code-controlled rules)."""
                rows = vector_store.search(query=query, num_results=num_results * 4, is_open=True)
                rows = [row for row in rows if float(row["score"]) >= MIN_SCORE]

                best_per_call: dict[str, dict] = {}
                for row in rows:  # sorted best first: the first chunk per call is its best
                    if row["call_id"] not in best_per_call:
                        best_per_call[row["call_id"]] = {
                            "call_id": row["call_id"],
                            "title": row["title"],
                            "deadline": str(row["deadline"]),
                            "submission": "accepting submissions now"
                            if row["status"] == "open"
                            else "opens soon, preparation can start now",
                            "can_apply": True,
                            "url": row["url"],
                            "excerpt": row["text"][:300] + "...",
                            "score": round(float(row["score"]), 3),
                        }
                    if len(best_per_call) == num_results:
                        break
                return json.dumps(list(best_per_call.values()), indent=2)

            def get_call_details(call_id: str) -> str:
                """Return title, deadline, status, link and the start of the text of one call."""
                with vector_store.connection() as conn:
                    rows = conn.execute(
                        f"""SELECT call_id, title, deadline, status, is_open, url, text
                            FROM {vector_store.table_name}
                            WHERE call_id = %s
                            ORDER BY chunk_id""",
                        (call_id,),
                    ).fetchall()
                if not rows:
                    return json.dumps({"error": f"No call found with id {call_id}"})
                first = rows[0]
                return json.dumps(
                    {
                        "call_id": first[0],
                        "title": first[1],
                        "deadline": str(first[2]),
                        "status": first[3],
                        "is_open": first[4],
                        "url": first[5],
                        "text_start": " ".join(row[6] for row in rows)[:1500] + "...",
                    },
                    indent=2,
                )

            tools.append(
                ToolInfo(
                    name="search_calls",
                    spec={
                        "type": "function",
                        "function": {
                            "name": "search_calls",
                            "description": (
                                "Search AVAILABLE EU funding calls (Horizon Europe: status open or "
                                "forthcoming) by research topic, using semantic search over the call "
                                "texts. Returns one entry per call with title, deadline, submission "
                                "info, link, a text excerpt and a relevance score."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The research topic, e.g. 'road traffic monitoring'",
                                    },
                                    "num_results": {"type": "integer", "default": 5},
                                },
                                "required": ["query"],
                            },
                        },
                    },
                    exec_fn=search_calls,
                )
            )
            tools.append(
                ToolInfo(
                    name="get_call_details",
                    spec={
                        "type": "function",
                        "function": {
                            "name": "get_call_details",
                            "description": (
                                "Get the details of ONE funding call by its call_id: title, deadline, "
                                "status, link and the start of the call text. Use it when the user "
                                "asks about a specific call."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "call_id": {
                                        "type": "string",
                                        "description": "e.g. 'HORIZON-CL5-2027-06-D6-04'",
                                    },
                                },
                                "required": ["call_id"],
                            },
                        },
                    },
                    exec_fn=get_call_details,
                )
            )

        # Genie as a managed MCP tool (my create_mcp_tools is a normal function)
        if genie_space_id:
            host = self.workspace_client.config.host.rstrip("/")
            tools.extend(
                create_mcp_tools(
                    w=self.workspace_client,
                    url_list=[f"{host}/api/2.0/mcp/genie/{genie_space_id}"],
                )
            )
        self._tools_dict = {tool.name: tool for tool in tools}

    def get_tool_specs(self) -> list[dict]:
        """Return tool specifications for the Responses API."""
        return [
            {
                "type": "function",
                "name": tool_info.spec["function"]["name"],
                "description": tool_info.spec["function"].get("description", ""),
                "parameters": tool_info.spec["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for tool_info in self._tools_dict.values()
        ]

    @mlflow.trace(span_type=SpanType.TOOL)
    def execute_tool(self, tool_name: str, args: dict) -> Any:  # noqa: ANN401
        """Execute the specified tool with the given arguments."""
        return self._tools_dict[tool_name].exec_fn(**args)

    @mlflow.trace(span_type=SpanType.LLM, name="llm_call")
    @backoff.on_exception(backoff.expo, openai.RateLimitError)
    def call_llm(self, messages: list[dict[str, Any]], allow_tools: bool = True) -> dict[str, Any]:
        """Call the model and return one Responses output item (a tool call or a message)."""
        tool_kwargs = {"tools": self.get_tool_specs()} if allow_tools and self._tools_dict else {}
        response = self.model_serving_client.responses.create(
            model=self.llm_endpoint,
            input=messages,
            max_output_tokens=2048,
            **tool_kwargs,
        )
        for item in response.output:
            if getattr(item, "type", None) != "function_call":
                continue
            call_id = getattr(item, "call_id", None) or getattr(item, "id", str(uuid4()))
            return self.create_function_call_item(
                id=call_id,
                call_id=call_id,
                name=item.name,
                arguments=item.arguments,
            )
        return self.create_text_output_item(text=response.output_text or "", id=response.id or str(uuid4()))

    def handle_tool_call(self, tool_call: dict[str, Any], messages: list[dict[str, Any]]) -> ResponsesAgentStreamEvent:
        """Run one tool call, add its output to the history and return it as an event."""
        args = json.loads(tool_call["arguments"])
        logger.info(f"Calling tool: {tool_call['name']}({args})")
        try:
            result = str(self.execute_tool(tool_name=tool_call["name"], args=args))
        except Exception as e:  # noqa: BLE001  the model gets the error instead of a crash
            result = f"Error: {e}"
        tool_call_output = self.create_function_call_output_item(tool_call["call_id"], result)
        messages.append(tool_call_output)
        return ResponsesAgentStreamEvent(type="response.output_item.done", item=tool_call_output)

    @mlflow.trace(span_type=SpanType.RETRIEVER, name="memory_load")
    def load_memory(self, session_id: str) -> list[dict[str, Any]]:
        """Load previous messages from Lakebase memory."""
        if self.memory:
            return self.memory.load_messages(session_id)
        return []

    @mlflow.trace(span_type=SpanType.CHAIN, name="memory_save")
    def save_memory(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Save new messages to Lakebase memory."""
        self.memory.save_messages(session_id, messages)

    def _extract_output_items(self, events: list[ResponsesAgentStreamEvent]) -> list[dict[str, Any]]:
        """Extract all Responses output items from completed stream events."""
        items = []
        for e in events:
            if e.type != "response.output_item.done":
                continue
            items.append(e.item if isinstance(e.item, dict) else e.item.model_dump())
        return items

    def _run_tool_loop(
        self, messages: list[dict[str, Any]], max_iter: int = MAX_ITER
    ) -> list[ResponsesAgentStreamEvent]:
        """Run the LLM <-> tool loop; the last LLM call gets no tools, so it must answer."""
        events: list[ResponsesAgentStreamEvent] = []
        for i in range(max_iter):
            last_msg = messages[-1]
            if last_msg.get("type") == "function_call":
                events.append(self.handle_tool_call(last_msg, messages))
                continue
            last_round = i == max_iter - 1
            if last_round:  # no tools now: tell the model to answer with what it has
                messages.append(
                    {"role": "user", "content": "Write your final answer now, using the tool results above."}
                )
            llm_output = self.call_llm(messages, allow_tools=not last_round)
            messages.append(llm_output)
            events.append(ResponsesAgentStreamEvent(type="response.output_item.done", item=llm_output))
            if llm_output.get("type") == "message":
                return events
        events.append(
            ResponsesAgentStreamEvent(
                type="response.output_item.done",
                item=self.create_text_output_item("Max iterations reached. Stopping.", str(uuid4())),
            )
        )
        return events

    @mlflow.trace(span_type=SpanType.CHAIN)
    def call_and_run_tools(
        self,
        request_input: list[dict[str, Any]],
        previous_messages: list[dict[str, Any]] | None = None,
        request_id: str | None = None,
        session_id: str | None = None,
    ) -> list[ResponsesAgentStreamEvent]:
        """Build the messages, tag the trace, run the loop and save memory."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if previous_messages:
            messages.extend(previous_messages)
        messages.extend(request_input)

        # Task 1: version and session metadata on every trace
        mlflow.update_current_trace(
            tags={
                "agent_version": AGENT_VERSION,
                "git_sha": os.getenv("GIT_SHA", "local"),
                "deployment_name": os.getenv("DATABRICKS_APP_NAME", os.getenv("MODEL_SERVING_ENDPOINT_NAME", "local")),
                "model_version": os.getenv("MODEL_VERSION", "local"),
            },
            metadata=({"mlflow.trace.session": session_id} if session_id else {}),
            client_request_id=request_id,
        )

        events = self._run_tool_loop(messages)

        if session_id and self.memory:
            # My design: save only the question and the final answer (not tool calls/results)
            final_messages = [item for item in self._extract_output_items(events) if item.get("type") == "message"]
            self.save_memory(session_id, request_input + final_messages)
        return events

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Answer one request (non-streaming)."""
        events = list(self.predict_stream(request))
        return ResponsesAgentResponse(output=self._extract_output_items(events), custom_outputs=request.custom_inputs)

    @mlflow.trace(span_type=SpanType.AGENT)
    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Answer one request as a stream of events: load memory, run tools, save memory."""
        custom = request.custom_inputs or {}
        session_id = custom.get("session_id")
        request_id = custom.get("request_id")

        previous_messages = self.load_memory(session_id) if session_id and self.memory else []
        request_input = [i.model_dump() for i in request.input]
        yield from self.call_and_run_tools(
            request_input=request_input,
            previous_messages=previous_messages,
            request_id=request_id,
            session_id=session_id,
        )


def create_funding_agent(cfg: ProjectConfig) -> FundingAgent:
    """Build the agent from project_config.yml (used by the notebooks)."""
    return FundingAgent(
        llm_endpoint=cfg.llm_endpoint,
        system_prompt=SYSTEM_PROMPT,
        catalog=cfg.catalog,
        schema=cfg.schema,
        genie_space_id=cfg.genie_space_id,
        lakebase_project_id=cfg.lakebase_project_id,
        embedding_endpoint=cfg.embedding_endpoint,
    )
