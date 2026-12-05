"""The operational agent.

It observes (session phase, data quality, drift, matured labels), decides which tool to
use next, runs it, and writes a trace of every step. No LLM is used: the decisions come
from the fixed rules in policy.py, which is allowed by the brief and is reproducible.

Tools (the `action` in every trace line):
  FETCH, VALIDATE, DRIFT_CHECK, PREDICT, ABSTAIN, SUBMIT,
  RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, ERROR

States shown at /agent/status:
  STARTING, OFFLINE_IDLE, WAITING, PROCESSING, SUBMITTED, SUBMIT_FAILED, CLOSED, FINISHED,
  CONFIG_ERROR
"""
import copy
import logging
import threading
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import alerts
from . import metrics as m
from . import model as M
from . import policy
from .client import TransportError
from .config import Settings
from .data import COLUMNS, canonical_sha256, file_sha256, load_csv_bars, validate_bars
from .drift import check_data_drift, check_performance_drift
from .features import build_features, build_labels
from .registry import Registry, now_utc, write_json_atomic
from .store import Store
from .train import dvc_md5, run_training

log = logging.getLogger("nvda.agent")
SEND_CENTRALLY = {"VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
                  "PROMOTE", "REJECT", "ABSTAIN", "ERROR"}
RETRYABLE = {429, 500, 502, 503, 504}


def parse_utc(text) -> float | None:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).astimezone(
            timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


class Agent:
    def __init__(self, settings: Settings, client=None, registry: Registry | None = None,
                 store: Store | None = None, sleep=time.sleep):
        self.s = settings
        self.client = client
        self.registry = registry or Registry(settings.model_dir)
        self.store = store or Store(settings.evidence_path, settings.state_dir)
        self.sleep = sleep
        self.model, self.manifest = None, None
        self.model_lock = threading.Lock()
        self.train_lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.latest_prediction = None
        self.evidence_deadline = None
        self.status = self.store.load_state("agent_state", {
            "last_event_id": None, "state": "STARTING", "last_action": None,
            "drift_detected": False, "last_receipt_id": None, "warmed_up": False,
            "finished": False, "was_drifting": False, "events_since_retrain": 0,
            "retrain_blocked": False, "seen_issues": []})
        self.history = self.store.load_state("history", {})        # date -> valid bar
        self.forecasts = self.store.load_state("forecasts", {})    # as_of -> our forecast
        last = self.store.load_state("latest_prediction", None)
        self.latest_prediction = last
        m.init_metrics()
        for name, limit in policy.DRIFT_THRESHOLDS.items():
            m.DRIFT_THRESHOLD.labels(name).set(limit)

    # ------------------------------------------------------------------ helpers
    def _save_status(self, **changes) -> None:
        self.status.update(changes)
        self.store.save_state("agent_state", self.status)

    def model_version(self):
        return self.manifest["model_version"] if self.manifest else None

    def trace(self, action: str, outcome: str, details: dict, event_id=None, session_id=None):
        """Write one line of evidence; in replay also queue it for the central API."""
        record = {"timestamp_utc": now_utc(), "roll_no": self.s.roll_no,
                  "session_id": session_id or self.s.session_id or "offline",
                  "event_id": event_id, "action": action, "outcome": str(outcome),
                  "model_version": self.model_version(), "details": details}
        evidence_id = None
        if self.s.data_mode == "replay" and action in SEND_CENTRALLY:
            evidence_id = f"{event_id or 'session'}-{action.lower()}-{uuid.uuid4().hex[:10]}"
            self.store.queue_evidence({"schema_version": "1.0", "roll_no": self.s.roll_no,
                                       "session_id": record["session_id"], "event_id": event_id,
                                       "evidence_id": evidence_id,
                                       "timestamp_utc": record["timestamp_utc"], "action": action,
                                       "outcome": record["outcome"],
                                       "model_version": record["model_version"],
                                       "details": details})
            record["evidence_id"] = evidence_id
        self.store.append("agent_events.jsonl", record)
        self._save_status(last_action=action)
        try:
            alerts.record(action, record["outcome"], details, event_id, record["timestamp_utc"])
        except Exception:                                              # noqa: BLE001
            log.exception("could not record the alert")      # an alert must never stop the agent
        log.info("agent %s -> %s", action, outcome, extra={"event": action, "event_id": event_id})
        return evidence_id

    def reload_model(self) -> None:
        model, manifest = self.registry.load_current()
        with self.model_lock:
            self.model, self.manifest = model, manifest
        m.set_serving_model(self.model_version())
        if manifest:
            write_json_atomic(self.store.evidence / "model_manifest.json", manifest)

    # ---------------------------------------------------------------- bootstrap
    def bootstrap(self) -> None:
        """Load the serving model. If none exists yet, train one from the development CSV."""
        self.reload_model()
        if self.model is None:
            try:
                checked = validate_bars(load_csv_bars(self.s.dataset_path))
                result = run_training(
                    checked.frame, self.registry, trigger="bootstrap",
                    tracking_uri=self.s.mlflow_tracking_uri,
                    data_version={"path": self.s.dataset_path,
                                  "sha256": file_sha256(self.s.dataset_path),
                                  "dvc_md5": dvc_md5(self.s.dataset_path),
                                  "rows": int(len(checked.frame))})
                self.reload_model()
                self.trace("TRAIN", result["outcome"], _slim(result))
            except Exception as exc:                                   # noqa: BLE001
                self.trace("ERROR", "bootstrap_failed", {"error": repr(exc)})
        if not self.history:
            try:
                self._merge_history(validate_bars(load_csv_bars(self.s.dataset_path)).frame)
            except Exception:                                          # noqa: BLE001
                pass

    # ------------------------------------------------------------- history/data
    def _merge_history(self, clean: pd.DataFrame, raw_dates=None) -> pd.DataFrame:
        """Latest snapshot is authoritative for the dates it covers; older dates are kept."""
        covered = [str(d) for d in (raw_dates or list(clean["date"])) if d]
        # If stored prices disagree with the new snapshot on shared dates (for example a
        # different split-adjustment basis), the stored history cannot be mixed with it.
        shared = [(self.history[r["date"]]["close"], r["close"]) for r in clean.to_dict("records")
                  if r["date"] in self.history]
        if len(shared) >= 20 and np.median([abs(a / b - 1) for a, b in shared]) > 0.005:
            self.history = {}
            self.trace("VALIDATE", "HISTORY_RESET", {"reason": "stored history does not match "
                       "the snapshot price basis", "shared_dates": len(shared)})
        if covered:
            lo, hi = min(covered), max(covered)
            for d in [d for d in self.history if lo <= d <= hi]:
                del self.history[d]                    # snapshot replaces its own date range
        for row in clean.to_dict("records"):
            self.history[row["date"]] = {c: row[c] for c in COLUMNS}
        self.store.save_state("history", self.history)
        return self.history_frame()

    def history_frame(self, through: str | None = None) -> pd.DataFrame:
        dates = sorted(d for d in self.history if through is None or d <= through)
        frame = pd.DataFrame([self.history[d] for d in dates], columns=COLUMNS)
        return frame.astype({"open": float, "high": float, "low": float, "close": float,
                             "volume": "int64"}) if len(frame) else frame

    def _count_new_issues(self, issues: list) -> int:
        seen = set(self.status.get("seen_issues", []))
        fresh = [f"{i.get('date')}|{i.get('code')}" for i in issues]
        new = [k for k in fresh if k not in seen]
        if new:
            m.VALIDATION_FAILURES.inc(len(new))
            self._save_status(seen_issues=sorted(seen | set(new))[-500:])
        return len(new)

    # ------------------------------------------------------------ label settling
    def _settle(self, frame: pd.DataFrame) -> list:
        """A forecast made at date d is settled once the next valid close is visible."""
        dates = list(frame["date"])
        position = {d: i for i, d in enumerate(dates)}
        for d, fc in self.forecasts.items():
            if fc.get("settled") or fc.get("status") != "PREDICTED" or d not in position:
                continue
            i = position[d]
            if i + 1 >= len(dates):
                continue
            up = float(frame["close"].iloc[i + 1] > frame["close"].iloc[i])
            fc.update(settled=True, outcome_up=int(up), outcome_date=dates[i + 1],
                      brier=(fc["probability_up"] - up) ** 2,
                      baseline_brier=(fc["baseline_prob"] - up) ** 2,
                      correct=bool((fc["probability_up"] > 0.5) == bool(up)))
            m.MATURED.labels("correct" if fc["correct"] else "wrong").inc()
        self.store.save_state("forecasts", self.forecasts)
        settled = [self.forecasts[d] for d in sorted(self.forecasts) if self.forecasts[d].get("settled")]
        recent = settled[-policy.PERF_WINDOW:]
        if recent:
            m.ROLLING_BRIER.labels("model").set(float(np.mean([s["brier"] for s in recent])))
            m.ROLLING_BRIER.labels("baseline").set(float(np.mean([s["baseline_brier"] for s in recent])))
        return settled

    # ------------------------------------------------------------- one decision
    def decide(self, frame: pd.DataFrame, raw_bars: list, as_of: str, issues: list,
               event_id=None, session_id=None) -> dict:
        """VALIDATE -> DRIFT_CHECK -> PREDICT or ABSTAIN. Returns the decision, no I/O to the API."""
        as_of_ok = len(frame) > 0 and frame["date"].iloc[-1] == as_of
        self.trace("VALIDATE", "OK" if not issues else ("AS_OF_INVALID" if not as_of_ok else "ISSUES"),
                   {"rows_received": len(raw_bars), "rows_valid": int(len(frame)),
                    "issues": issues[:20], "as_of_bar_valid": bool(as_of_ok)}, event_id, session_id)
        settled = self._settle(frame) if as_of_ok else []
        trained_through = self.manifest.get("trained_through") if self.manifest else None

        # drift is measured on valid rows only; bad rows are a data-quality matter
        data_drift = check_data_drift(frame, trained_through) if len(frame) else {
            "status": "INSUFFICIENT_DATA", "detected": False, "statistics": {}}
        perf_drift = check_performance_drift(settled)
        drifting = bool(data_drift["detected"] or perf_drift["detected"])
        for name, value in data_drift.get("statistics", {}).items():
            m.DRIFT_STATISTIC.labels(name).set(value)
        m.DRIFT_DETECTED.set(1 if drifting else 0)
        m.PERF_DRIFT.set(1 if perf_drift["detected"] else 0)
        # two more drift views, shown on the dashboard and saved with the check (display only:
        # they do not trigger retraining, the frozen policy above does)
        labels = build_labels(frame).dropna() if len(frame) else pd.Series(dtype=float)
        base_rate = getattr(self.model, "base_rate", None)
        recent_probs = [self.forecasts[d]["probability_up"] for d in sorted(self.forecasts)
                        if self.forecasts[d].get("status") == "PREDICTED"][-policy.PERF_WINDOW:]
        label_shift = {"recent_up_fraction": round(float(labels.iloc[-policy.PERF_WINDOW:].mean()), 4)
                       if len(labels) else None, "training_up_fraction":
                       round(base_rate, 4) if base_rate is not None else None,
                       "window": policy.PERF_WINDOW}
        prediction_shift = {"recent_mean_probability": round(float(np.mean(recent_probs)), 4)
                            if recent_probs else None, "training_up_fraction":
                            label_shift["training_up_fraction"], "predictions": len(recent_probs)}
        for window, value in (("recent", label_shift["recent_up_fraction"]),
                              ("training", label_shift["training_up_fraction"])):
            if value is not None:
                m.LABEL_UP_FRACTION.labels(window).set(value)
        if recent_probs:
            m.PREDICTION_MEAN.labels("recent").set(prediction_shift["recent_mean_probability"])
        if base_rate is not None:
            m.PREDICTION_MEAN.labels("training").set(base_rate)
        worst = max(data_drift.get("statistics", {"-": 0.0}).items(), key=lambda kv: kv[1])
        drift_evidence = self.trace(
            "DRIFT_CHECK", "DETECTED" if drifting else data_drift["status"],
            {"statistic": worst[1], "threshold": policy.DRIFT_THRESHOLDS.get(worst[0]),
             "feature": worst[0], "window": policy.DRIFT_WINDOW, "method": "two-sample KS",
             "data_drift": data_drift, "performance_drift": perf_drift,
             "label_shift": label_shift, "prediction_shift": prediction_shift},
            event_id, session_id)
        self._save_status(drift_detected=drifting)

        decision = {"drift_detected": drifting, "drift_evidence_id": drift_evidence,
                    "data_drift": data_drift, "perf_drift": perf_drift, "frame": frame}
        with self.model_lock:
            model, manifest = self.model, self.manifest
        if not as_of_ok:
            return {**decision, "status": "ABSTAINED", "reason_code": "INVALID_DATA"}
        features = build_features(frame).iloc[[-1]]
        if len(frame) < 30 or features.isna().any(axis=1).iloc[0]:
            return {**decision, "status": "ABSTAINED", "reason_code": "INSUFFICIENT_DATA"}
        if model is None:
            return {**decision, "status": "ABSTAINED", "reason_code": "MODEL_UNAVAILABLE"}
        if manifest["trained_through"] > as_of:
            # the model has seen dates after this event: using it would be leakage
            return {**decision, "status": "ABSTAINED", "reason_code": "MODEL_UNAVAILABLE",
                    "needs_training": True}
        p = float(model.predict_proba_up(features)[0])
        baseline = M.baseline_prob(build_labels(frame), len(frame) - 1)
        self.trace("PREDICT", "UP" if p > 0.5 else "DOWN",
                   {"probability_up": round(p, 6), "baseline_prob": round(baseline, 6),
                    "model_sha256": manifest["model_sha256"]}, event_id, session_id)
        return {**decision, "status": "PREDICTED", "reason_code": "OK", "probability_up": p,
                "baseline_prob": baseline, "manifest": manifest}

    def build_envelope(self, decision: dict, session_id, event_id, as_of, target_date,
                       data_sha256) -> dict:
        manifest = decision.get("manifest") or self.manifest or {}
        predicted = decision["status"] == "PREDICTED"
        p = round(decision["probability_up"], 6) if predicted else None
        return {
            "schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": session_id,
            "event_id": event_id, "symbol": "NVDA", "as_of": as_of, "target_date": target_date,
            "status": decision["status"],
            "direction": ("UP" if p > 0.5 else "DOWN") if predicted else None,
            "probability_up": p,
            "model_version": manifest.get("model_version"),
            "model_sha256": manifest.get("model_sha256"),
            "trained_through": manifest.get("trained_through"),
            "data_sha256": data_sha256,
            "drift_detected": bool(decision["drift_detected"]),
            "reason_code": decision["reason_code"],
        }

    # --------------------------------------------------------------- submission
    def submit(self, record: dict, deadline: float | None) -> dict:
        """Send the SAME saved payload until accepted, the deadline passes, or a final error."""
        payload, session_id, event_id = record["payload"], record["payload"]["session_id"], \
            record["payload"]["event_id"]
        backoff = 1.0
        while not self.stop_flag.is_set():
            record["attempts"] += 1
            status, body, error, retry_after = None, None, None, None
            try:
                reply = self.client.post_prediction(payload)
                status, body, retry_after = reply.status, reply.body, reply.retry_after
            except TransportError as exc:
                error = f"transport: {exc}"
            accepted = status in (200, 201) and isinstance(body, dict) and body.get("receipt_id")
            if status is not None and not accepted:
                error = f"{body.get('error_code')}: {body.get('message')}" if isinstance(body, dict) else "error"
            self.store.append("predictions.jsonl", {
                "timestamp_utc": now_utc(), "roll_no": self.s.roll_no, "session_id": session_id,
                "event_id": event_id, "attempt_no": record["attempts"], "payload": payload,
                "http_status": status, "receipt": body if accepted else None, "error": error})
            if accepted:
                first_time = record.get("receipt") is None
                record.update(receipt=body, state="ACCEPTED")
                self.store.save_event(session_id, event_id, record)
                if first_time:
                    m.PREDICTIONS.labels(payload["status"]).inc()
                self._save_status(last_receipt_id=body["receipt_id"], state="SUBMITTED")
                self.trace("SUBMIT", "ACCEPTED", {"http_status": status, "attempts": record["attempts"],
                                                  "receipt_id": body["receipt_id"]}, event_id, session_id)
                return record
            m.SUBMISSION_FAILURES.inc()
            self.store.save_event(session_id, event_id, record)
            final = status is not None and status not in RETRYABLE      # 401/403/409/422
            wait = retry_after if retry_after is not None else backoff
            out_of_time = deadline is not None and time.time() + wait >= deadline
            if final or out_of_time or record["attempts"] >= 30:
                record["state"] = "FAILED" if final else "PENDING"
                self.store.save_event(session_id, event_id, record)
                self._save_status(state="SUBMIT_FAILED")
                self.trace("SUBMIT", "FAILED", {"http_status": status, "error": error,
                                                "attempts": record["attempts"],
                                                "will_retry": not final}, event_id, session_id)
                return record
            self.sleep(wait)
            backoff = min(backoff * 2, 8.0)
        return record

    # ------------------------------------------------------------ event handling
    def process_event(self, session: dict) -> None:
        session_id, event_id = session["session_id"], session["event_id"]
        deadline = parse_utc(session.get("deadline_utc"))
        existing = self.store.get_event(session_id, event_id)
        if existing and existing.get("state") == "ACCEPTED":
            return                                        # one decision per event, already done
        if existing and existing.get("state") == "FAILED":
            return                                        # final error (409/422/401/403): never re-decide
        if existing and existing.get("payload"):
            self.submit(existing, deadline)               # restart or timeout: resend the same bytes
            return

        started = time.perf_counter()
        self._save_status(state="PROCESSING", last_event_id=event_id)
        if self.registry.pointer().get("version") != self.model_version():
            self.reload_model()                           # e.g. after a manual `make train`
        reply = self.client.get_bars(self.s.bars_limit)
        body = reply.body
        if reply.status != 200 or body.get("event_id") != event_id or \
                body.get("session_id") != session_id or body.get("as_of") != session["as_of"]:
            self.trace("FETCH", "MISMATCH_OR_ERROR", {"http_status": reply.status,
                       "expected_event": event_id, "got_event": body.get("event_id")},
                       event_id, session_id)
            return                                        # discard and poll again
        raw_bars = body.get("bars") if isinstance(body.get("bars"), list) else []
        snapshot_path = self.store.archive_snapshot(session_id, event_id, body)
        data_sha = canonical_sha256(raw_bars)
        self.trace("FETCH", "OK", {"rows": len(raw_bars), "data_sha256": data_sha,
                                   "snapshot": snapshot_path}, event_id, session_id)

        checked = validate_bars(raw_bars)
        self._count_new_issues(checked.issues)
        raw_dates = [b.get("date") for b in raw_bars if isinstance(b, dict) and
                     isinstance(b.get("date"), str) and len(b["date"]) == 10]
        frame = self._merge_history(checked.frame, raw_dates)
        frame = frame[frame["date"] <= session["as_of"]].reset_index(drop=True)

        decision = self.decide(frame, raw_bars, session["as_of"], checked.issues, event_id, session_id)
        if decision.get("needs_training"):
            self._retrain(frame, "cutoff_guard", event_id, session_id, data_sha, None)
            decision = self.decide(frame, raw_bars, session["as_of"], checked.issues, event_id, session_id)
        if decision["status"] == "ABSTAINED":
            self.trace("ABSTAIN", decision["reason_code"], {"issues": checked.issues[:20]},
                       event_id, session_id)
        envelope = self.build_envelope(decision, session_id, event_id, session["as_of"],
                                       session["next_session"], data_sha)
        record = {"payload": envelope, "receipt": None, "attempts": 0, "state": "PENDING",
                  "saved_utc": now_utc()}
        self.store.save_event(session_id, event_id, record)          # persist BEFORE sending
        self.latest_prediction = envelope
        self.store.save_state("latest_prediction", envelope)
        if decision["status"] == "PREDICTED":
            self.forecasts[session["as_of"]] = {
                "event_id": event_id, "status": "PREDICTED", "settled": False,
                "probability_up": envelope["probability_up"],
                "baseline_prob": decision["baseline_prob"],
                "model_version": envelope["model_version"]}
            self.store.save_state("forecasts", self.forecasts)
            m.LAST_PROBABILITY.set(envelope["probability_up"])
        m.LATENCY.observe(time.perf_counter() - started)
        m.EVENTS.labels(decision["status"]).inc()
        m.LAST_EVENT_TIME.set(time.time())
        self._save_status(last_event_time_utc=now_utc(),
                          events_handled=int(self.status.get("events_handled", 0)) + 1)
        self.submit(record, deadline)

        # adaptation happens AFTER the prediction is sent, in the background
        self._maybe_retrain(decision, frame, event_id, session_id, data_sha)

    def _maybe_retrain(self, decision, frame, event_id, session_id, data_sha) -> None:
        drifting = decision["drift_detected"]
        since = self.status.get("events_since_retrain", 0) + 1
        new_alert = drifting and (not self.status.get("was_drifting")
                                  or since >= policy.RETRAIN_COOLDOWN_EVENTS)
        retry_blocked = self.status.get("retrain_blocked", False)
        self._save_status(was_drifting=drifting, events_since_retrain=since)
        if not (new_alert or retry_blocked):
            return
        trigger = "drift_alert" if new_alert else "resume_blocked_retrain"
        self.trace("RETRAIN_REQUESTED", trigger,
                   {"trigger_evidence_id": decision["drift_evidence_id"],
                    "drifted_features": decision["data_drift"].get("drifted_features", []),
                    "performance_drift": decision["perf_drift"]["detected"]}, event_id, session_id)
        self._save_status(events_since_retrain=0)
        threading.Thread(target=self._retrain, name="retrain", daemon=True, args=(
            frame.copy(), trigger, event_id, session_id, data_sha,
            decision["drift_evidence_id"])).start()

    def _retrain(self, frame, trigger, event_id, session_id, data_sha, trigger_evidence) -> dict | None:
        if not self.train_lock.acquire(blocking=False):
            return None                                   # a retraining job is already running
        m.RETRAIN_RUNNING.set(1)
        try:
            version = {"path": f"snapshot:{session_id}/{event_id}", "sha256": data_sha,
                       "rows": int(len(frame)), "last_date": str(frame["date"].iloc[-1])}
            result = run_training(frame, self.registry, trigger=trigger, data_version=version,
                                  tracking_uri=self.s.mlflow_tracking_uri,
                                  ignore_incumbent=(trigger == "cutoff_guard"))
            base = {"trigger_evidence_id": trigger_evidence, "data_version": version}
            if result["outcome"] == "blocked":
                self._save_status(retrain_blocked=True)
                self.trace("TRAIN", "BLOCKED", {**base, "reason": result["reason"]},
                           event_id, session_id)
                return result
            self._save_status(retrain_blocked=False)
            self.trace("TRAIN", "COMPLETED", {**base, "candidate_version": result["candidate_version"],
                       "family": result["family"], "label_cutoff": result["label_cutoff"],
                       "trained_through": result["trained_through"],
                       "walk_forward": result["walk_forward"],
                       "mlflow_run_id": result["mlflow_run_id"]}, event_id, session_id)
            self.trace("QUALITY_CHECK", "PASS" if result["gate"]["passed"] else "FAIL",
                       {"candidate": result["holdout_candidate"],
                        "incumbent": result["holdout_incumbent"], "gate": result["gate"],
                        "candidate_version": result["candidate_version"]}, event_id, session_id)
            if result["outcome"] == "promoted":
                self.reload_model()
                self.trace("PROMOTE", "DEPLOYED", {
                    "old_version": result["old_version"], "new_version": result["candidate_version"],
                    "new_model_sha256": result["model_sha256"],
                    "serving_version_after_reload": self.model_version(),
                    "serving": self.model_version() == result["candidate_version"]},
                    event_id, session_id)
            else:
                self.trace("REJECT", "KEPT_INCUMBENT", {
                    "candidate_version": result["candidate_version"],
                    "serving_version": self.model_version(), "gate": result["gate"]},
                    event_id, session_id)
            m.RETRAINS.labels(result["outcome"]).inc()
            return result
        except Exception as exc:                                       # noqa: BLE001
            m.RETRAINS.labels("failed").inc()
            self.trace("ERROR", "retrain_failed", {"error": repr(exc)}, event_id, session_id)
            return None
        finally:
            m.RETRAIN_RUNNING.set(0)
            self.train_lock.release()

    # ------------------------------------------------------------------ polling
    def poll_once(self) -> float:
        """One look at the instructor API. Returns how many seconds to wait before the next."""
        wait = float(self.s.poll_seconds)
        try:
            reply = self.client.get_session()
        except TransportError as exc:
            log.warning("session poll failed: %s", exc)
            return wait
        if reply.status in (401, 403):
            self._save_status(state="CONFIG_ERROR")
            log.error("credentials rejected by the market API (HTTP %s)", reply.status)
            return max(wait, 15.0)
        if reply.status != 200:
            return reply.retry_after or wait
        session = reply.body
        if isinstance(session.get("poll_seconds"), (int, float)) and session["poll_seconds"] > 0:
            wait = float(session["poll_seconds"])
        self.poll_wait = wait                              # shown on the web page
        if session.get("session_id") != self.s.session_id:
            log.error("session id mismatch: expected %s", self.s.session_id)
            self._save_status(state="CONFIG_ERROR")
            return wait
        if session.get("evidence_deadline_utc"):
            self.evidence_deadline = parse_utc(session["evidence_deadline_utc"])
        phase = session.get("phase")
        if phase == "WAITING":
            if not self.status.get("warmed_up"):
                self._warm_up()
            self._save_status(state="WAITING")
        elif phase == "OPEN" and session.get("event_id"):
            self.process_event(session)
        elif phase == "CLOSED" and session.get("event_id"):
            pending = self.store.get_event(session["session_id"], session["event_id"])
            if pending and pending.get("state") == "PENDING" and not pending.get("recovery_tried"):
                pending["recovery_tried"] = True          # identical retry can recover a receipt
                self.submit(pending, time.time() + 1)
            if self.status.get("state") not in ("SUBMIT_FAILED",):
                self._save_status(state="CLOSED")
        elif phase == "FINISHED" and not self.status.get("finished"):
            self._finish(session)
        return wait

    def _warm_up(self) -> None:
        try:
            reply = self.client.get_bars(self.s.bars_limit)
        except TransportError:
            return
        if reply.status == 200 and isinstance(reply.body.get("bars"), list):
            checked = validate_bars(reply.body["bars"])
            frame = self._merge_history(checked.frame)
            self.trace("FETCH", "WARM_UP", {"rows": len(reply.body["bars"]),
                                            "rows_valid": int(len(checked.frame))})
            self._save_status(warmed_up=True)
            # If the serving model was trained on dates after this history, it cannot be used
            # for the first event. Retrain now, while waiting, so the first event is not late.
            last = str(checked.frame["date"].iloc[-1]) if len(checked.frame) else None
            if last and self.manifest and self.manifest["trained_through"] > last:
                frame = frame[frame["date"] <= last].reset_index(drop=True)
                self._retrain(frame, "cutoff_guard", None, self.s.session_id,
                              canonical_sha256(reply.body["bars"]), None)

    def _finish(self, session: dict) -> None:
        """Replay is over: use the final bar to settle the last forecast, then stop predicting."""
        try:
            reply = self.client.get_bars(self.s.bars_limit)
            if reply.status == 200 and isinstance(reply.body.get("bars"), list):
                self.store.archive_snapshot(session["session_id"], "FINISHED", reply.body)
                checked = validate_bars(reply.body["bars"])
                raw_dates = [b.get("date") for b in reply.body["bars"] if isinstance(b, dict)
                             and isinstance(b.get("date"), str) and len(b["date"]) == 10]
                settled = self._settle(self._merge_history(checked.frame, raw_dates))
                self.trace("FETCH", "FINISHED", self.performance_summary(settled),
                           None, session["session_id"])
        except TransportError:
            return                                        # try again on the next poll
        self._save_status(state="FINISHED", finished=True)

    def performance_summary(self, settled=None) -> dict:
        settled = settled if settled is not None else [
            f for f in self.forecasts.values() if f.get("settled")]
        if not settled:
            return {"matured_labels": 0}
        y = np.array([s["outcome_up"] for s in settled])
        p = np.array([s["probability_up"] for s in settled])
        b = np.array([s["baseline_prob"] for s in settled])
        return {"matured_labels": int(len(settled)), **M.score(p, b, y)}

    # ---------------------------------------------------------------- evidence
    def deliver_evidence(self) -> int:
        """Send queued agent events. Runs in its own thread so it never delays a prediction."""
        delivered = 0
        pending = self.store.pending_evidence()
        m.EVIDENCE_PENDING.set(len(pending))
        if self.evidence_deadline and time.time() > self.evidence_deadline:
            return 0
        for path, rec in pending:
            if self.stop_flag.is_set():
                break
            rec["attempts"] += 1
            status, body, error = None, None, None
            try:
                reply = self.client.post_agent_event(rec["payload"])
                status, body = reply.status, reply.body
            except TransportError as exc:
                error = f"transport: {exc}"
            ok = status in (200, 201)
            if ok:
                rec["receipt"] = body
                delivered += 1
                m.EVIDENCE_SENT.inc()
            elif status is not None and status not in RETRYABLE:
                rec["dead"], error = True, f"{body.get('error_code')}: {body.get('message')}"
            self.store.update_evidence(path, rec)
            self.store.append("agent_receipts.jsonl", {
                "timestamp_utc": now_utc(), "payload": rec["payload"], "http_status": status,
                "receipt": body if ok else None, "error": error})
            if status == 429 or error and error.startswith("transport"):
                break                                     # back off; try again on the next round
        m.EVIDENCE_PENDING.set(len(self.store.pending_evidence()))
        return delivered

    # --------------------------------------------------------------- offline run
    def offline_cycle(self) -> dict | None:
        """Offline mode: one local decision from the CSV. Never contacts the instructor API."""
        raw = load_csv_bars(self.s.dataset_path)
        checked = validate_bars(raw)
        self._count_new_issues(checked.issues)
        frame = checked.frame
        self.trace("FETCH", "CSV", {"rows": len(raw), "path": self.s.dataset_path})
        if not len(frame):
            return None
        as_of = frame["date"].iloc[-1]
        decision = self.decide(frame, raw, as_of, checked.issues)
        envelope = self.build_envelope(decision, "offline", None, as_of, None, canonical_sha256(raw))
        self.latest_prediction = envelope
        self.store.save_state("latest_prediction", envelope)
        if decision["status"] == "PREDICTED":
            m.LAST_PROBABILITY.set(envelope["probability_up"])
        self._save_status(state="OFFLINE_IDLE")
        return envelope

    # ---------------------------------------------------------------- main loop
    def run_forever(self) -> None:
        self.bootstrap()
        if self.s.data_mode == "offline":
            try:
                self.offline_cycle()
            except Exception as exc:                                   # noqa: BLE001
                m.AGENT_ERRORS.inc()
                self.trace("ERROR", "offline_cycle_failed", {"error": repr(exc)})
            return
        threading.Thread(target=self._evidence_loop, name="evidence", daemon=True).start()
        while not self.stop_flag.is_set():
            try:
                wait = self.poll_once()
            except Exception as exc:                                   # noqa: BLE001
                m.AGENT_ERRORS.inc()
                log.exception("agent loop error")
                self.trace("ERROR", "loop_error", {"error": repr(exc)},
                           self.status.get("last_event_id"))
                wait = float(self.s.poll_seconds)
            if self.status.get("finished"):
                break                                     # stop prediction polling
            self.stop_flag.wait(wait)

    def _evidence_loop(self) -> None:
        while not self.stop_flag.is_set():
            try:
                self.deliver_evidence()
            except Exception:                                          # noqa: BLE001
                log.exception("evidence delivery error")
            self.stop_flag.wait(3)


def _slim(result: dict) -> dict:
    keep = ("outcome", "candidate_version", "family", "trained_through", "label_cutoff",
            "gate", "holdout_candidate", "mlflow_run_id", "reason", "data_version")
    return copy.deepcopy({k: result[k] for k in keep if k in result})
