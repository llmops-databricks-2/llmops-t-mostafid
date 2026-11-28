"""Print the spans of one trace: name, type and a short output."""

import os
import sys

import mlflow

from arxiv_curator.config import load_config

cfg = load_config("project_config.yml", "dev")
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
mlflow.set_tracking_uri("databricks")

trace = mlflow.get_trace(sys.argv[1])
print("TAGS:", trace.info.tags)
print("METADATA:", trace.info.trace_metadata)
for span in trace.data.spans:
    print(f"- {span.name} ({span.span_type}): {str(span.outputs)[:300]}")
