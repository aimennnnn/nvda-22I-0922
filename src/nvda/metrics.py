"""Prometheus metrics. The six names required by the brief come first."""
from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures", "Bars rejected by validation")
DRIFT_DETECTED = Gauge("nvda_drift_detected", "1 while drift is detected, else 0")
RETRAINS = Counter("nvda_model_retrains", "Retraining results", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing time, polling excluded",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures", "Failed submission attempts")

# extra metrics for the dashboard
DRIFT_STATISTIC = Gauge("nvda_drift_statistic", "KS statistic per monitored series", ["feature"])
DRIFT_THRESHOLD = Gauge("nvda_drift_threshold", "Frozen KS threshold per series", ["feature"])
LABEL_UP_FRACTION = Gauge("nvda_label_up_fraction", "Share of UP days (label shift view)", ["window"])
PREDICTION_MEAN = Gauge("nvda_prediction_mean", "Mean probability_up (prediction shift view)", ["window"])
PERF_DRIFT = Gauge("nvda_performance_drift_detected", "1 while performance drift is detected")
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Mean Brier of recent matured forecasts", ["source"])
MATURED = Counter("nvda_matured_labels", "Forecasts whose outcome became known", ["result"])
EVENTS = Counter("nvda_events_processed", "OPEN events handled", ["decision"])
LAST_EVENT_TIME = Gauge("nvda_last_event_timestamp_seconds", "Unix time of the last handled event")
LAST_PROBABILITY = Gauge("nvda_last_probability_up", "Most recent probability_up")
MODEL_INFO = Gauge("nvda_model_info", "1 for the model version that is serving", ["version"])
MODEL_READY = Gauge("nvda_model_ready", "1 if a model is loaded")
EVIDENCE_PENDING = Gauge("nvda_evidence_pending", "Agent events not yet delivered centrally")
EVIDENCE_SENT = Counter("nvda_evidence_delivered", "Agent events accepted centrally")
AGENT_ERRORS = Counter("nvda_agent_errors", "Unexpected errors inside the agent loop")
RETRAIN_RUNNING = Gauge("nvda_retrain_in_progress", "1 while a retraining job runs")


def init_metrics() -> None:
    """Make every series visible at /metrics before the first event."""
    for s in ("PREDICTED", "ABSTAINED"):
        PREDICTIONS.labels(s).inc(0)
    for o in ("promoted", "rejected", "failed"):
        RETRAINS.labels(o).inc(0)
    for s in ("model", "baseline"):
        ROLLING_BRIER.labels(s).set(0)
    for w in ("recent", "training"):
        LABEL_UP_FRACTION.labels(w).set(0)
        PREDICTION_MEAN.labels(w).set(0)
    for r in ("correct", "wrong"):
        MATURED.labels(r).inc(0)
    for d in ("PREDICTED", "ABSTAINED"):
        EVENTS.labels(d).inc(0)
    for gauge in (DRIFT_DETECTED, PERF_DRIFT, MODEL_READY, EVIDENCE_PENDING, RETRAIN_RUNNING):
        gauge.set(0)


def set_serving_model(version: str | None) -> None:
    MODEL_INFO.clear()
    if version:
        MODEL_INFO.labels(version).set(1)
    MODEL_READY.set(1 if version else 0)
