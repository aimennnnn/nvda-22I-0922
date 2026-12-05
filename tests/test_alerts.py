"""Alerts shown on the web page (and sent to Slack from the hosted copy)."""
import pytest
from fastapi.testclient import TestClient
from test_agent import make_settings

from nvda import alerts
from nvda.agent import Agent
from nvda.api import create_app


@pytest.fixture(autouse=True)
def clean_alerts():
    alerts.clear()
    yield
    alerts.clear()


def test_drift_alerts_once_when_it_starts_and_once_when_it_clears():
    details = {"feature": "ret1", "statistic": 0.74, "threshold": 0.5}
    alerts.record("DRIFT_CHECK", "OK", details, "evt-1", "2026-01-01T00:00:00Z")
    alerts.record("DRIFT_CHECK", "DETECTED", details, "evt-2", "2026-01-01T00:00:01Z")
    alerts.record("DRIFT_CHECK", "DETECTED", details, "evt-3", "2026-01-01T00:00:02Z")
    alerts.record("DRIFT_CHECK", "OK", details, "evt-4", "2026-01-01T00:00:03Z")
    got = alerts.recent()
    assert [a["level"] for a in got] == ["ok", "warning"]                  # newest first
    assert "ret1" in got[1]["message"] and "0.74" in got[1]["message"]
    assert got[1]["event_id"] == "evt-2"


def test_routine_steps_are_not_alerts_and_repeats_are_counted():
    alerts.record("PREDICT", "UP", {}, "evt-1", "t1")
    alerts.record("SUBMIT", "ACCEPTED", {"http_status": 200}, "evt-1", "t1")
    assert alerts.recent() == []
    for n in range(3):
        alerts.record("SUBMIT", "FAILED", {"http_status": 503}, f"evt-{n}", f"t{n}")
    got = alerts.recent()
    assert len(got) == 1 and got[0]["count"] == 3 and got[0]["level"] == "critical"
    assert got[0]["event_id"] == "evt-2"


def test_retraining_outcomes_are_alerts():
    alerts.record("RETRAIN_REQUESTED", "drift_alert", {}, "evt-5", "t")
    alerts.record("PROMOTE", "DEPLOYED", {"new_version": "nvda-v2"}, "evt-5", "t")
    alerts.record("REJECT", "KEPT_INCUMBENT", {"candidate_version": "nvda-v3",
                                               "serving_version": "nvda-v2"}, "evt-9", "t")
    messages = [a["message"] for a in alerts.recent()]
    assert messages == ["New model nvda-v3 rejected, kept nvda-v2", "New model deployed: nvda-v2",
                        "Retraining started (drift_alert)"]


def test_alert_goes_to_slack_only_when_a_webhook_is_set(monkeypatch):
    sent = []
    monkeypatch.setattr(alerts, "_send", lambda webhook, text: sent.append((webhook, text)))
    monkeypatch.delenv("DIRECT_SLACK_WEBHOOK_URL", raising=False)
    alerts.record("ERROR", "loop_error", {}, None, "t")
    assert sent == []
    monkeypatch.setenv("DIRECT_SLACK_WEBHOOK_URL", "https://hooks.example.test/abc")
    alerts.record("ABSTAIN", "VALIDATION_FAILED", {}, "evt-3", "t")
    import time
    time.sleep(0.2)
    assert len(sent) == 1 and "evt-3" in sent[0][1] and "WARNING" in sent[0][1]


def test_agent_steps_reach_the_alerts_endpoint_and_the_page(tmp_path):
    agent = Agent(make_settings(tmp_path, mode="offline"), client=None)
    with TestClient(create_app(agent, start_agent=False)) as api:
        assert api.get("/alerts").json() == {"alerts": []}
        agent.trace("ABSTAIN", "VALIDATION_FAILED", {"issues": ["close is null"]}, "evt-7", "s-1")
        got = api.get("/alerts").json()["alerts"]
        assert len(got) == 1 and got[0]["event_id"] == "evt-7" and got[0]["level"] == "warning"
        assert "<h2>Alerts</h2>" in api.get("/").text
