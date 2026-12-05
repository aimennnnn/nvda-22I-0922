"""Agent tests against the local mock of the instructor API (no network)."""
import json
import re

import pytest
from conftest import frame_to_bars, make_frame

from nvda.agent import Agent
from nvda.config import Settings, validate_settings
from nvda.data import canonical_sha256
from nvda.mock import LocalClient, MockMarket

REQUIRED_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                 "target_date", "status", "direction", "probability_up", "model_version",
                 "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"}
WARMUP = 480


def make_settings(tmp_path, mode="replay"):
    csv = tmp_path / "nvda.csv"
    if not csv.exists():
        make_frame().iloc[:WARMUP].to_csv(csv, index=False)   # development data = warm-up rows
    return Settings(roll_no="22I-0922", data_mode=mode, dataset_path=str(csv),
                    market_api_url="http://mock", market_api_token="tok", session_id="mock-01",
                    poll_seconds=1, bars_limit=750, evidence_path=str(tmp_path / "evidence"),
                    model_dir=str(tmp_path / "models"), state_dir=str(tmp_path / "state"),
                    mlflow_tracking_uri="")


@pytest.fixture
def world(tmp_path):
    market = MockMarket(frame_to_bars(make_frame()), warmup=WARMUP, token="tok", roll_no="22I-0922")
    agent = Agent(make_settings(tmp_path), client=LocalClient(market, "tok"), sleep=lambda s: None)
    agent.bootstrap()
    agent.poll_once()                                    # WAITING: warm-up
    return market, agent, tmp_path


def lines(tmp_path, name):
    path = tmp_path / "evidence" / name
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_prediction_follows_the_contract(world):
    market, agent, tmp_path = world
    market.advance()
    agent.poll_once()
    payload, receipt = market.predictions["evt-0001"]
    assert set(payload) == REQUIRED_KEYS
    assert payload["status"] == "PREDICTED" and payload["roll_no"] == "22I-0922"
    assert 0.0 <= payload["probability_up"] <= 1.0
    assert payload["direction"] == ("UP" if payload["probability_up"] > 0.5 else "DOWN")
    assert re.fullmatch(r"[0-9a-f]{64}", payload["model_sha256"])
    assert payload["trained_through"] <= payload["as_of"] < payload["target_date"]
    snapshot = json.loads((tmp_path / "evidence/snapshots/mock-01/evt-0001.json").read_text())
    assert payload["data_sha256"] == canonical_sha256(snapshot["bars"])
    assert agent.status["last_receipt_id"] == receipt["receipt_id"]


def test_repeated_poll_is_not_a_new_trading_day(world):
    market, agent, tmp_path = world
    market.advance()
    for _ in range(4):
        agent.poll_once()
    assert len(market.predictions) == 1
    assert len(lines(tmp_path, "predictions.jsonl")) == 1          # one request, one receipt


def test_transient_failures_retry_the_same_payload(world):
    market, agent, tmp_path = world
    market.advance()
    market.fail_next = [503, 429]
    agent.poll_once()
    attempts = lines(tmp_path, "predictions.jsonl")
    assert [a["http_status"] for a in attempts] == [503, 429, 201]
    assert attempts[0]["payload"] == attempts[1]["payload"] == attempts[2]["payload"]
    assert attempts[2]["receipt"]["status"] == "ACCEPTED" and attempts[0]["receipt"] is None


def test_restart_keeps_the_saved_decision(world):
    market, agent, tmp_path = world
    market.advance()
    market.fail_next = [503] * 60                                   # every attempt fails
    agent.poll_once()
    saved = agent.store.get_event("mock-01", "evt-0001")
    assert saved["state"] == "PENDING" and "evt-0001" not in market.predictions
    market.fail_next = []
    restarted = Agent(make_settings(tmp_path), client=LocalClient(market, "tok"), sleep=lambda s: None)
    restarted.bootstrap()
    restarted.poll_once()
    assert market.predictions["evt-0001"][0] == saved["payload"]    # same bytes, not a new forecast


def test_conflicting_second_submission_is_refused_by_the_contract(world):
    market, agent, _ = world
    market.advance()
    agent.poll_once()
    payload = dict(market.predictions["evt-0001"][0])
    assert market.post_prediction(payload, "tok").status == 200     # identical retry
    payload["probability_up"] = 0.99
    payload["direction"] = "UP"
    assert market.post_prediction(payload, "tok").status == 409     # different payload


@pytest.mark.parametrize("fault", ["null_close", "negative_volume", "bad_ohlc", "duplicate_date"])
def test_malformed_latest_bar_gives_an_abstention(world, fault):
    market, agent, tmp_path = world
    market.faults[1] = fault
    market.advance()
    agent.poll_once()
    payload = market.predictions["evt-0001"][0]
    assert payload["status"] == "ABSTAINED" and payload["reason_code"] == "INVALID_DATA"
    assert payload["direction"] is None and payload["probability_up"] is None
    assert any(e["action"] == "ABSTAIN" for e in lines(tmp_path, "agent_events.jsonl"))


def test_old_bad_row_is_dropped_but_prediction_continues(world):
    market, agent, _ = world
    market.faults[1] = "old_bad_row"
    market.advance()
    agent.poll_once()
    assert market.predictions["evt-0001"][0]["status"] == "PREDICTED"


def test_every_event_sends_a_drift_check_as_evidence(world):
    market, agent, tmp_path = world
    for _ in range(3):
        market.advance()
        agent.poll_once()
        market.close()
    agent.deliver_evidence()
    sent = [p for p, _ in market.evidence.values() if p["action"] == "DRIFT_CHECK"]
    assert {p["event_id"] for p in sent} == {"evt-0001", "evt-0002", "evt-0003"}
    assert all({"statistic", "threshold", "window"} <= set(p["details"]) for p in sent)
    receipts = lines(tmp_path, "agent_receipts.jsonl")
    assert receipts and all(r["receipt"]["status"] == "ACCEPTED" for r in receipts)


def test_retraining_records_gate_and_outcome(world):
    market, agent, tmp_path = world
    market.advance()
    agent.poll_once()
    before = agent.model_version()
    result = agent._retrain(agent.history_frame(), "drift_alert", "evt-0001", "mock-01", "0" * 64, "e1")
    actions = [e["action"] for e in lines(tmp_path, "agent_events.jsonl")]
    assert "TRAIN" in actions and "QUALITY_CHECK" in actions
    if result["outcome"] == "promoted":
        assert "PROMOTE" in actions and agent.model_version() == result["candidate_version"]
    else:
        assert "REJECT" in actions and agent.model_version() == before


def test_finished_phase_settles_last_forecast_and_stops(world):
    market, agent, _ = world
    market.advance()
    agent.poll_once()
    market.finish()
    agent.poll_once()
    assert agent.status["state"] == "FINISHED"
    assert agent.performance_summary()["matured_labels"] == 1


def test_offline_mode_needs_no_credentials_and_no_client(tmp_path):
    settings = make_settings(tmp_path, mode="offline")
    agent = Agent(settings, client=None)                  # any API call would raise an error
    agent.run_forever()
    assert agent.status["state"] == "OFFLINE_IDLE"
    assert agent.latest_prediction["status"] == "PREDICTED"
    assert not (tmp_path / "evidence" / "predictions.jsonl").exists()   # nothing was submitted


def test_replay_mode_rejects_missing_credentials(tmp_path):
    s = make_settings(tmp_path)
    broken = Settings(**{**s.__dict__, "market_api_token": ""})
    with pytest.raises(RuntimeError, match="MARKET_API_TOKEN"):
        validate_settings(broken)


def test_model_trained_past_the_replay_start_is_retrained_while_waiting(tmp_path):
    settings = make_settings(tmp_path)
    make_frame().to_csv(settings.dataset_path, index=False)   # development data runs past the start
    bars = frame_to_bars(make_frame())
    market = MockMarket(bars, warmup=WARMUP, token="tok", roll_no="22I-0922")
    agent = Agent(settings, client=LocalClient(market, "tok"), sleep=lambda s: None)
    agent.bootstrap()
    last_warmup_date = bars[WARMUP - 1]["date"]
    assert agent.manifest["trained_through"] > last_warmup_date
    agent.poll_once()                                    # WAITING: warm-up retrains the model
    assert agent.manifest["trained_through"] <= last_warmup_date
    market.advance()
    agent.poll_once()
    payload, _ = market.predictions["evt-0001"]
    assert payload["status"] == "PREDICTED"
    late = [e for e in lines(tmp_path, "agent_events.jsonl")
            if e["action"] == "TRAIN" and e["event_id"] == "evt-0001"]
    assert late == []                                    # nothing left to train when the event came
