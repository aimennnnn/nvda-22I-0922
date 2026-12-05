"""MLflow logging. Training must never fail because the tracking server is down,
so every call is wrapped: on any error we return None and carry on."""
import logging
import os

log = logging.getLogger("nvda.tracking")
EXPERIMENT = "nvda-direction"


def log_training_run(uri: str, run_name: str, params: dict, metrics: dict, tags: dict,
                     artifacts: list[str]) -> str | None:
    if not uri:
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
            for path in artifacts:
                if os.path.exists(path):
                    mlflow.log_artifact(path)
            return run.info.run_id
    except Exception as exc:                      # noqa: BLE001 - tracking is best-effort
        log.warning("MLflow logging skipped: %s", exc)
        return None
