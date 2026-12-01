"""Check where my dev MLflow experiment stores its traces."""

import mlflow

from arxiv_curator.config import load_config

cfg = load_config("project_config.yml", "dev")
mlflow.set_tracking_uri("databricks")  # use the Databricks workspace (my llmops profile)

experiment = mlflow.get_experiment_by_name(cfg.experiment_path)
print("experiment path:", cfg.experiment_path)

if experiment is None:
    print("-> does not exist yet")
else:
    print("-> exists, id:", experiment.experiment_id)
    print("-> trace location:", getattr(experiment, "trace_location", "not shown by this mlflow version"))
