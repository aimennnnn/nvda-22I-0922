"""The browser page for connecting to the market API."""
from fastapi.testclient import TestClient
from test_agent import make_settings

from nvda.agent import Agent
from nvda.api import create_app


def test_page_loads_and_connect_rejects_bad_input(tmp_path):
    agent = Agent(make_settings(tmp_path, mode="offline"), client=None)
    with TestClient(create_app(agent, start_agent=False)) as api:
        assert "Connect to the market API" in api.get("/").text
        assert api.get("/connection").json()["data_mode"] == "offline"
        bad_url = api.post("/connect", json={"market_api_url": "ftp://x", "market_api_token": "t",
                                             "session_id": "s"})
        assert bad_url.status_code == 422
        no_token = api.post("/connect", json={"market_api_url": "https://x.test",
                                              "market_api_token": "", "session_id": "s"})
        assert no_token.status_code == 422
        assert api.get("/connection").json()["data_mode"] == "offline"     # nothing changed


def test_connect_switches_to_replay_and_never_returns_the_token(tmp_path):
    agent = Agent(make_settings(tmp_path, mode="offline"), client=None)
    with TestClient(create_app(agent, start_agent=False)) as api:
        reply = api.post("/connect", json={"market_api_url": "http://127.0.0.1:9/v1",
                                           "market_api_token": "secret-token", "session_id": "s-1"})
        assert reply.status_code == 200 and reply.json()["ok"]
        info = api.get("/connection").json()
        assert info == {"data_mode": "replay", "market_api_url": "http://127.0.0.1:9",
                        "session_id": "s-1", "roll_no": "22I-0922", "key_required": False}
        assert "secret-token" not in reply.text + api.get("/connection").text + api.get("/").text


def test_activity_tells_the_page_when_things_last_happened(tmp_path):
    agent = Agent(make_settings(tmp_path, mode="offline"), client=None)
    with TestClient(create_app(agent, start_agent=False)) as api:
        before = api.get("/activity").json()
        assert before["events_handled"] == 0 and before["last_event_time_utc"] is None
        assert before["poll_seconds"] > 0 and before["server_time_utc"]
        agent._save_status(events_handled=3, last_event_time_utc="2026-01-01T00:00:00Z")
        after = api.get("/activity").json()
        assert after["events_handled"] == 3 and after["last_event_time_utc"] == "2026-01-01T00:00:00Z"
        assert "What is happening now" in api.get("/").text
