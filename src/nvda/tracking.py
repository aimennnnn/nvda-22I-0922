"""MLflow logging. Training must never fail because the tracking server is down,
so every call is wrapped: on any error we return None and carry on."""
import logging
import os
import time

log = logging.getLogger("nvda.tracking")
EXPERIMENT = "nvda-direction"
ATTEMPTS = 4
WAIT_SECONDS = 5


def log_training_run(uri: str, run_name: str, params: dict, metrics: dict, tags: dict,
                     artifacts: list[str]) -> str | None:
    if not uri:
        return None
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    for attempt in range(1, ATTEMPTS + 1):        # the server may still be starting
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
        except Exception as exc:                  # noqa: BLE001 - tracking is best-effort
            log.warning("MLflow logging attempt %d/%d failed: %s", attempt, ATTEMPTS, exc)
            if attempt < ATTEMPTS:
                time.sleep(WAIT_SECONDS)
    return None
