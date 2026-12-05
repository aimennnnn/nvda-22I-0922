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
