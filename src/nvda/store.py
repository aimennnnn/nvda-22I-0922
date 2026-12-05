"""Everything the agent must remember across restarts, as plain files.

evidence/  (for the instructor)      state/  (the agent's own memory)
  predictions.jsonl                    agent_state.json
  agent_events.jsonl                   history.json      valid bars by date
  agent_receipts.jsonl                 forecasts.json    our forecasts, settled later
  snapshots/<session>/<event>.json     events/<session>__<event>.json   payload + receipt
                                       outbox/<evidence_id>.json        evidence to deliver
"""
import json
import re
import threading
from pathlib import Path

from .registry import now_utc, write_json_atomic

_lock = threading.Lock()


def _safe(name) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


class Store:
    def __init__(self, evidence_path: str, state_dir: str):
        self.evidence = Path(evidence_path)
        self.state = Path(state_dir)
        for d in (self.evidence / "snapshots", self.state / "events", self.state / "outbox"):
            d.mkdir(parents=True, exist_ok=True)

    # ---- generic helpers ----
    def append(self, filename: str, record: dict) -> None:
        with _lock, open(self.evidence / filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _read(self, path: Path, default):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return default

    def load_state(self, name: str, default):
        return self._read(self.state / f"{name}.json", default)

    def save_state(self, name: str, obj) -> None:
        with _lock:
            write_json_atomic(self.state / f"{name}.json", obj)

    # ---- raw snapshots: written once, never overwritten ----
    def archive_snapshot(self, session_id, event_id, body: dict) -> str:
        folder = self.evidence / "snapshots" / _safe(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{_safe(event_id)}.json"
        if not path.exists():
            write_json_atomic(path, {"received_utc": now_utc(), **body})
        return str(path)

    # ---- one record per event: the exact payload, then its receipt ----
    def _event_path(self, session_id, event_id) -> Path:
        return self.state / "events" / f"{_safe(session_id)}__{_safe(event_id)}.json"

    def get_event(self, session_id, event_id) -> dict | None:
        return self._read(self._event_path(session_id, event_id), None)

    def save_event(self, session_id, event_id, record: dict) -> None:
        with _lock:
            write_json_atomic(self._event_path(session_id, event_id), record)

    # ---- evidence outbox ----
    def queue_evidence(self, payload: dict) -> None:
        with _lock:
            write_json_atomic(self.state / "outbox" / f"{_safe(payload['evidence_id'])}.json",
                              {"payload": payload, "receipt": None, "attempts": 0, "dead": False})

    def pending_evidence(self) -> list:
        items = []
        for path in sorted((self.state / "outbox").glob("*.json"), key=lambda p: p.stat().st_mtime):
            rec = self._read(path, None)
            if rec and not rec.get("receipt") and not rec.get("dead"):
                items.append((path, rec))
        return items

    def update_evidence(self, path: Path, rec: dict) -> None:
        with _lock:
            write_json_atomic(path, rec)
