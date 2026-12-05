"""The five student-hosted endpoints and the required metric names."""
from fastapi.testclient import TestClient
from test_agent import make_settings

from nvda.agent import Agent
from nvda.api import create_app

REQUIRED_METRICS = ['nvda_predictions_total{status="PREDICTED"}',
                    'nvda_predictions_total{status="ABSTAINED"}',
                    "nvda_data_validation_failures_total", "nvda_drift_detected",
                    'nvda_model_retrains_total{outcome="promoted"}',
                    'nvda_model_retrains_total{outcome="rejected"}',
                    'nvda_model_retrains_total{outcome="failed"}',
                    "nvda_prediction_latency_seconds_bucket", "nvda_submission_failures_total"]


def test_endpoints_before_and_after_the_model_is_ready(tmp_path):
    agent = Agent(make_settings(tmp_path, mode="offline"), client=None)
    with TestClient(create_app(agent, start_agent=False)) as api:
        assert api.get("/health").json()["status"] == "ok"
        assert api.get("/ready").status_code == 503          # alive, but no model yet
        assert api.get("/prediction/latest").status_code == 404
        text = api.get("/metrics").text
        assert all(name in text for name in REQUIRED_METRICS)   # visible before the first event

        agent.run_forever()                                   # offline: train, predict once, stop
        ready = api.get("/ready")
        assert ready.status_code == 200 and ready.json() == {"ready": True, "model_version": "nvda-v1"}
        assert api.get("/prediction/latest").json()["status"] == "PREDICTED"
        status = api.get("/agent/status").json()
        assert set(status) == {"roll_no", "last_event_id", "state", "last_action", "model_version",
                               "drift_detected", "last_receipt_id"}
        assert status["roll_no"] == "22I-0922" and status["state"] == "OFFLINE_IDLE"
