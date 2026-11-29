"""Check whether the app's service principal secrets exist in my UC schema (values are NOT printed)."""

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
for key in ["databricks_client_id", "databricks_client_secret"]:
    name = f"llmops_dev.t_mostafid.{key}"
    try:
        w.secrets_uc.get_secret(full_name=name, include_value=False)
        print(f"{name}: exists")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: ERROR {type(e).__name__}: {e}")
