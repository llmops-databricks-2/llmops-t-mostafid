"""Grant the app's secret permissions and the runtime principal's trace permissions (dev)."""

from databricks.sdk import WorkspaceClient

from arxiv_curator.app_permissions import grant_app_secret_access, grant_runtime_trace_access
from arxiv_curator.config import load_config

cfg = load_config("project_config.yml", "dev")
w = WorkspaceClient()

# 1. The app's own identity: may only read the two secrets
app = next(a for a in w.apps.list() if "agent-funding-scout" in a.name)
app_principal = app.service_principal_client_id
grant_app_secret_access(w, cfg.catalog, cfg.schema, app_principal)
print(f"Secret access granted to app '{app.name}' (identity {app_principal[:8]}...)")

# 2. The runtime service principal (stored in the secret): may read/write the trace tables
runtime_principal = w.secrets_uc.get_secret(
    full_name=f"{cfg.catalog}.{cfg.schema}.databricks_client_id", include_value=True
).effective_value
grant_runtime_trace_access(w, cfg.catalog, cfg.schema, runtime_principal)
print(f"Trace table access granted to runtime principal {runtime_principal[:8]}...")
