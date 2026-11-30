"""Call the deployed Funding Scout app with my OAuth login and print its answer."""

import sys
import uuid

import requests
from databricks.sdk import WorkspaceClient

question = sys.argv[1] if len(sys.argv) > 1 else "Which calls fit intelligent transport systems for road safety?"

w = WorkspaceClient()
app = w.apps.get(name="agent-funding-scout-dev")
headers = w.config.authenticate()  # my OAuth token, not stored anywhere

response = requests.post(
    f"{app.url}/invocations",
    headers=headers,
    json={
        "input": [{"role": "user", "content": question}],
        "custom_inputs": {"session_id": str(uuid.uuid4())},
    },
    timeout=300,
)
print("HTTP status:", response.status_code)

data = response.json()
for item in data.get("output", []):
    if item.get("type") == "message":
        print("ANSWER:", item["content"][0]["text"])
