"""A local copy of the instructor API contract, built from the development CSV.

Used only for development and tests (the brief asks for a student-made mock).
MockMarket is plain Python; mock_server.py puts it behind HTTP.
"""
import copy
import time
import uuid

from .client import Reply


def _utc(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def apply_shift(bars: list, start: int, factor: float) -> list:
    """Simulate a regime change from row `start`: returns, range and volume grow by `factor`.
    The result is still valid OHLCV, so this is drift, not bad data."""
    out = copy.deepcopy(bars)
    prev = out[start - 1]["close"]
    for i in range(start, len(out)):
        ret = (bars[i]["close"] / bars[i - 1]["close"] - 1) * factor
        close = max(prev * (1 + ret), 0.01)
        k = close / bars[i]["close"]
        open_ = bars[i]["open"] * k
        mid = (bars[i]["high"] + bars[i]["low"]) / 2 * k
        half = (bars[i]["high"] - bars[i]["low"]) / 2 * k * factor
        out[i].update(open=open_, close=close, high=max(mid + half, open_, close),
                      low=max(min(mid - half, open_, close), 0.01),
                      volume=int(bars[i]["volume"] * factor))
        prev = close
    return out


class MockMarket:
    def __init__(self, bars: list, warmup: int, session_id="mock-01", token="mock-token",
                 roll_no="22I-0000", window_seconds=90, poll_seconds=1):
        self.bars, self.warmup = bars, warmup
        self.session_id, self.token, self.roll_no = session_id, token, roll_no
        self.window_seconds, self.poll_seconds = window_seconds, poll_seconds
        self.released = 0                 # number of events released so far
        self.phase = "WAITING"
        self.deadline = None
        self.predictions = {}             # event_id -> (payload, receipt)
        self.evidence = {}                # evidence_id -> (payload, receipt)
        self.faults = {}                  # event number -> fault name
        self.fail_next = []               # queue of HTTP statuses to return from POST /predictions

    # ---- instructor controls ----
    @property
    def total_events(self) -> int:
        return len(self.bars) - self.warmup - 1      # last bar is only the final outcome

    def advance(self) -> bool:
        if self.released >= self.total_events:
            self.phase = "FINISHED"
            return False
        self.released += 1
        self.phase, self.deadline = "OPEN", time.time() + self.window_seconds
        return True

    def close(self) -> None:
        if self.phase == "OPEN":
            self.phase = "CLOSED"

    def finish(self) -> None:
        self.phase = "FINISHED"

    # ---- helpers ----
    def _as_of_index(self) -> int:
        return self.warmup + self.released - 1

    def _event_id(self):
        return f"evt-{self.released:04d}" if self.released else None

    def _auth(self, token):
        return None if token == self.token else Reply(401, {"error_code": "UNAUTHORIZED",
                                                           "message": "invalid credentials"})

    # ---- contract endpoints ----
    def session(self, token=None) -> Reply:
        if (bad := self._auth(token)):
            return bad
        body = {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY",
                "phase": self.phase, "as_of": None, "next_session": None, "event_id": None,
                "deadline_utc": None, "poll_seconds": self.poll_seconds}
        if self.phase in ("OPEN", "CLOSED"):
            i = self._as_of_index()
            body.update(as_of=self.bars[i]["date"], next_session=self.bars[i + 1]["date"],
                        event_id=self._event_id(), deadline_utc=_utc(self.deadline))
        elif self.phase == "FINISHED":
            body.update(as_of=self.bars[min(self._as_of_index() + 1, len(self.bars) - 1)]["date"],
                        evidence_deadline_utc=_utc(time.time() + 600))
        return Reply(200, body)

    def get_bars(self, limit=750, token=None) -> Reply:
        if (bad := self._auth(token)):
            return bad
        if self.phase == "WAITING":
            visible, event_id, as_of = self.bars[: self.warmup], None, None
        elif self.phase == "FINISHED":
            visible = self.bars[: min(self._as_of_index() + 2, len(self.bars))]
            event_id, as_of = None, visible[-1]["date"]
        else:
            visible = self.bars[: self._as_of_index() + 1]
            event_id, as_of = self._event_id(), visible[-1]["date"]
        rows = copy.deepcopy(visible[-limit:])
        fault = self.faults.get(self.released) if self.phase in ("OPEN", "CLOSED") else None
        if fault == "null_close":
            rows[-1]["close"] = None
        elif fault == "negative_volume":
            rows[-1]["volume"] = -100
        elif fault == "bad_ohlc":
            rows[-1]["high"] = rows[-1]["low"] * 0.5
        elif fault == "duplicate_date":
            rows.append({**rows[-1], "close": rows[-1]["close"] * 1.01,
                         "high": rows[-1]["high"] * 1.02})
        elif fault == "old_bad_row":
            rows[-5]["volume"] = -1
        return Reply(200, {"session_id": self.session_id, "event_id": event_id, "as_of": as_of,
                           "bars": rows})

    def post_prediction(self, payload: dict, token=None) -> Reply:
        if (bad := self._auth(token)):
            return bad
        if self.fail_next:
            status = self.fail_next.pop(0)
            return Reply(status, {"error_code": "INJECTED", "message": "injected failure"},
                         retry_after=0.01 if status == 429 else None)
        if payload.get("roll_no") != self.roll_no:
            return Reply(403, {"error_code": "IDENTITY", "message": "roll number mismatch"})
        event = payload.get("event_id")
        if event in self.predictions:
            old_payload, receipt = self.predictions[event]
            if old_payload == payload:
                return Reply(200, receipt)
            return Reply(409, {"error_code": "CONFLICT", "message": "different payload"})
        problems = self._check_prediction(payload)
        if problems:
            return Reply(422, {"error_code": "INVALID", "message": problems})
        if self.phase != "OPEN" or event != self._event_id() or time.time() > self.deadline:
            return Reply(409, {"error_code": "CLOSED", "message": "event closed or stale"})
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _utc(time.time()),
                   "status": "ACCEPTED"}
        self.predictions[event] = (copy.deepcopy(payload), receipt)
        return Reply(201, receipt)

    def _check_prediction(self, p: dict) -> str | None:
        required = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                    "target_date", "status", "direction", "probability_up", "model_version",
                    "model_sha256", "trained_through", "data_sha256", "drift_detected",
                    "reason_code"]
        missing = [k for k in required if k not in p]
        if missing:
            return f"missing keys {missing}"
        if p["session_id"] != self.session_id or p["symbol"] != "NVDA":
            return "wrong session or symbol"
        if not isinstance(p["drift_detected"], bool):
            return "drift_detected must be boolean"
        if p["status"] == "PREDICTED":
            prob = p["probability_up"]
            if not isinstance(prob, (int, float)) or not 0 <= prob <= 1:
                return "probability_up must be in [0,1]"
            if p["direction"] != ("UP" if prob > 0.5 else "DOWN"):
                return "direction does not match probability"
            if not p["trained_through"] or p["trained_through"] > p["as_of"]:
                return "trained_through must not exceed as_of"
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None:
                return "abstention must have null direction and probability"
            if p["reason_code"] not in ("INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE",
                                        "DRIFT_UNSAFE"):
                return "bad reason_code"
        else:
            return "bad status"
        return None

    def post_agent_event(self, payload: dict, token=None) -> Reply:
        if (bad := self._auth(token)):
            return bad
        required = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                    "timestamp_utc", "action", "outcome", "model_version", "details"]
        if [k for k in required if k not in payload] or not isinstance(payload["details"], dict):
            return Reply(422, {"error_code": "INVALID", "message": "bad evidence payload"})
        key = payload["evidence_id"]
        if key in self.evidence:
            old, receipt = self.evidence[key]
            return Reply(200, receipt) if old == payload else Reply(
                409, {"error_code": "CONFLICT", "message": "evidence_id reused"})
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _utc(time.time()),
                   "status": "ACCEPTED"}
        self.evidence[key] = (copy.deepcopy(payload), receipt)
        return Reply(201, receipt)


class LocalClient:
    """Same methods as MarketClient, but calls a MockMarket directly (no network)."""

    def __init__(self, market: MockMarket, token: str):
        self.market, self.token = market, token

    def get_session(self):
        return self.market.session(self.token)

    def get_bars(self, limit):
        return self.market.get_bars(limit, self.token)

    def post_prediction(self, payload):
        return self.market.post_prediction(payload, self.token)

    def post_agent_event(self, payload):
        return self.market.post_agent_event(payload, self.token)
