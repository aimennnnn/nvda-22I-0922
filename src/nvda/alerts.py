"""Alerts a person should see: shown on the web page and, if a webhook is set, sent to Slack.

The Compose stack already alerts through Prometheus and Alertmanager. The hosted copy is one
container with neither, so the agent raises its own alerts here from the steps it takes.
"""
from __future__ import annotations

import logging
import os
import threading
from collections import deque

log = logging.getLogger("nvda.alerts")

_recent: deque = deque(maxlen=50)
_lock = threading.Lock()
_drift_on = False


def describe(action: str, outcome: str, details: dict):
    """Return (level, message) for a step worth telling a person about, otherwise None."""
    global _drift_on
    if action == "DRIFT_CHECK":
        detected = outcome == "DETECTED"
        changed, _drift_on = detected != _drift_on, detected
        if not changed:
            return None
        if not detected:
            return "ok", "Drift cleared: the data looks normal again"
        stat, limit = details.get("statistic"), details.get("threshold")
        if isinstance(stat, (int, float)) and isinstance(limit, (int, float)) and stat > limit:
            return "warning", (f"Drift detected in {details.get('feature')} "
                               f"(KS {stat:.2f}, limit {limit:.2f})")
        return "warning", "Drift detected: the model is scoring worse than the baseline"
    if action == "ABSTAIN":
        return "warning", f"Bad data for this day, no prediction made ({outcome})"
    if action == "VALIDATE" and outcome == "HISTORY_RESET":
        return "warning", "Stored history did not match the new data, so it was reset"
    if action == "RETRAIN_REQUESTED":
        return "info", f"Retraining started ({outcome})"
    if action == "TRAIN" and outcome == "BLOCKED":
        return "warning", f"Retraining blocked: {details.get('reason')}"
    if action == "PROMOTE":
        return "ok", f"New model deployed: {details.get('new_version')}"
    if action == "REJECT":
        return "warning", (f"New model {details.get('candidate_version')} rejected, "
                           f"kept {details.get('serving_version')}")
    if action == "SUBMIT" and outcome == "FAILED":
        return "critical", f"Submission failed (HTTP {details.get('http_status')})"
    if action == "FETCH" and outcome == "MISMATCH_OR_ERROR":
        return "critical", f"Market API reply was wrong or failed (HTTP {details.get('http_status')})"
    if action == "FETCH" and outcome == "FINISHED":
        return "info", "Session finished"
    if action == "ERROR":
        return "critical", f"Agent error: {outcome}"
    return None


def record(action: str, outcome: str, details: dict, event_id, timestamp_utc: str) -> None:
    found = describe(action, str(outcome), details or {})
    if not found:
        return
    level, message = found
    with _lock:
        if _recent and _recent[0]["message"] == message:       # same alert again: count it
            _recent[0].update(count=_recent[0]["count"] + 1, time_utc=timestamp_utc,
                              event_id=event_id)
            return
        _recent.appendleft({"time_utc": timestamp_utc, "level": level, "message": message,
                            "event_id": event_id, "count": 1})
    webhook = os.getenv("DIRECT_SLACK_WEBHOOK_URL", "").strip()
    if webhook:
        text = f"[{level.upper()}] NVDA {os.getenv('ROLL_NO', '')}: {message}" + \
               (f" (event {event_id})" if event_id else "")
        threading.Thread(target=_send, args=(webhook, text), daemon=True).start()


def _send(webhook: str, text: str) -> None:
    import requests
    try:
        requests.post(webhook, json={"text": text}, timeout=5)
    except requests.RequestException as exc:
        log.warning("could not send the alert to Slack: %s", type(exc).__name__)


def recent() -> list[dict]:
    with _lock:
        return [dict(a) for a in _recent]


def clear() -> None:
    global _drift_on
    with _lock:
        _recent.clear()
    _drift_on = False
