"""Export every MLflow training run (params, metrics, tags) to one JSON file as evidence.

Run inside the app container:  python scripts/export_mlflow.py /evidence/mlflow_runs.json
"""
import json
import os
import sys

import mlflow

from nvda.tracking import EXPERIMENT


def main(out_path: str) -> None:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"]) \
        if experiment else []
    export = [{"run_id": r.info.run_id, "run_name": r.info.run_name, "status": r.info.status,
               "start_time_ms": r.info.start_time, "params": dict(r.data.params),
               "metrics": dict(r.data.metrics),
               "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
               "artifact_uri": r.info.artifact_uri} for r in runs]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"experiment": EXPERIMENT, "runs": export}, f, indent=2)
    print(f"exported {len(export)} runs to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/evidence/mlflow_runs.json")
