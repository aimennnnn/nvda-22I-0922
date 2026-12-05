"""Training pipeline: evaluate -> quality gate -> promote or reject -> record.

Run by hand:   python -m nvda.train --data data/train_snapshot.csv
Also called by the agent when drift is detected (see agent.py).
"""
import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd

from . import model as M
from . import policy
from .config import load_settings
from .data import file_sha256, load_csv_bars, validate_bars
from .registry import Registry, write_json_atomic
from .tracking import log_training_run

log = logging.getLogger("nvda.train")


def dvc_md5(data_path: str) -> str | None:
    """Read the DVC hash of a tracked file from its .dvc pointer, if there is one."""
    pointer = Path(str(data_path) + ".dvc")
    if pointer.exists():
        for line in pointer.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("- md5:"):
                return line.split(":", 1)[1].strip()
    return None


def run_training(frame: pd.DataFrame, registry: Registry, *, trigger: str,
                 data_version: dict, tracking_uri: str = "",
                 family: str | None = None, ignore_incumbent: bool = False) -> dict:
    """Train a candidate from `frame` (validated bars) and decide whether it serves.

    Returns a dict describing everything that happened; the agent logs it as evidence.
    outcome is one of: "blocked", "promoted", "rejected".
    """
    X, y, rows = M.training_table(frame)
    result = {"trigger": trigger, "data_version": data_version, "labelled_rows": int(len(rows))}
    needed = policy.MIN_TRAIN_ROWS + policy.HOLDOUT_ROWS
    if len(rows) < needed:
        result.update(outcome="blocked", reason=f"need {needed} labelled rows, have {len(rows)}")
        return result

    # 1) compare model families with walk-forward testing, pick the lower Brier score
    families = [family] if family else policy.FAMILIES
    wf = {f: M.walk_forward(X, y, rows, f) for f in families}
    chosen = min(wf, key=lambda f: wf[f].get("brier", 9.0))

    # 2) gate: candidate vs baseline and vs the model that is serving now, same holdout
    train_rows, test_rows = M.holdout_split(rows)
    candidate_eval = M.evaluate_on(M.fit(X, y, train_rows, chosen), X, y, test_rows)
    incumbent, incumbent_manifest = registry.load_current()
    if ignore_incumbent:      # the serving model was trained past this date: not a fair comparison
        incumbent = None
    incumbent_eval = M.evaluate_on(incumbent, X, y, test_rows) if incumbent else None
    gate = M.quality_gate(candidate_eval, incumbent_eval)

    # 3) final fit on all labelled rows; the last label uses the close of the last bar
    final = M.fit(X, y, rows[-policy.MAX_TRAIN_ROWS:], chosen)
    label_cutoff = str(frame["date"].iloc[rows[-1]])
    trained_through = str(frame["date"].iloc[min(rows[-1] + 1, len(frame) - 1)])
    manifest = registry.save_candidate(final, {
        "family": chosen, "shrink": final.shrink, "base_rate": final.base_rate,
        "features": final.features, "trained_through": trained_through,
        "label_cutoff": label_cutoff, "training_rows": int(min(len(rows), policy.MAX_TRAIN_ROWS)),
        "data_version": data_version, "trigger": trigger,
        "validation": {"walk_forward": wf, "holdout_candidate": candidate_eval,
                       "holdout_incumbent": incumbent_eval, "gate": gate},
    })
    version = manifest["model_version"]

    # 4) record in MLflow (best-effort), then promote or reject
    run_id = log_training_run(
        tracking_uri, run_name=f"{version}-{trigger}",
        params={"family": chosen, "shrink": final.shrink, "logreg_C": policy.LOGREG_C,
                "training_rows": manifest["training_rows"], "trained_through": trained_through,
                "holdout_rows": policy.HOLDOUT_ROWS, "trigger": trigger},
        metrics={**{f"wf_brier_{f}": m.get("brier") for f, m in wf.items()},
                 **{f"wf_skill_{f}": m.get("skill") for f, m in wf.items()},
                 "holdout_brier": candidate_eval["brier"],
                 "holdout_baseline_brier": candidate_eval["baseline_brier"],
                 "holdout_accuracy": candidate_eval["accuracy"],
                 "holdout_balanced_accuracy": candidate_eval.get("balanced_accuracy"),
                 "holdout_incumbent_brier": incumbent_eval["brier"] if incumbent_eval else None,
                 "gate_passed": 1.0 if gate["passed"] else 0.0},
        tags={"model_version": version, "model_sha256": manifest["model_sha256"],
              "data_sha256": data_version.get("sha256"), "dvc_md5": data_version.get("dvc_md5"),
              "data_path": data_version.get("path"),
              "git_commit": os.getenv("GIT_COMMIT", "unknown"),
              "app_version": os.getenv("APP_VERSION", "dev"), "decision":
              "promoted" if gate["passed"] else "rejected"},
        artifacts=[manifest["model_path"], str(Path(manifest["model_path"]).with_name("manifest.json"))],
    )
    manifest["mlflow_run_id"] = run_id
    write_json_atomic(Path(manifest["model_path"]).with_name("manifest.json"), manifest)

    reason = {"trigger": trigger, "gate": gate, "mlflow_run_id": run_id}
    old_version = incumbent_manifest["model_version"] if incumbent_manifest else None
    if gate["passed"]:
        registry.promote(version, reason)
    else:
        registry.reject(version, reason)
    result.update(outcome="promoted" if gate["passed"] else "rejected", candidate_version=version,
                  old_version=old_version, serving_version=registry.pointer().get("version"),
                  family=chosen, walk_forward=wf, holdout_candidate=candidate_eval,
                  holdout_incumbent=incumbent_eval, gate=gate, mlflow_run_id=run_id,
                  model_sha256=manifest["model_sha256"], trained_through=trained_through,
                  label_cutoff=label_cutoff)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description="Train a candidate model and run the quality gate")
    ap.add_argument("--data", default=None, help="CSV to train on (default: DATASET_PATH)")
    ap.add_argument("--trigger", default="manual")
    ap.add_argument("--family", default=None,
                    help="force one family, e.g. overfit_demo to demonstrate a rejection")
    args = ap.parse_args()
    s = load_settings()
    path = args.data or s.dataset_path
    history = Path(s.state_dir) / "history.json"
    if s.data_mode == "replay" and not args.data and history.exists():
        # during replay, train on the data visible so far (kept by the agent), not the CSV
        rows = json.loads(history.read_text(encoding="utf-8"))
        path = str(history)
        checked = validate_bars([rows[d] for d in sorted(rows)])
    else:
        checked = validate_bars(load_csv_bars(path))
    if checked.issues:
        log.warning("rejected %d bad rows: %s", len(checked.issues), checked.issues[:5])
    result = run_training(
        checked.frame, Registry(s.model_dir), trigger=args.trigger, family=args.family,
        tracking_uri=s.mlflow_tracking_uri,
        data_version={"path": path, "sha256": file_sha256(path), "dvc_md5": dvc_md5(path),
                      "rows": int(len(checked.frame)), "last_date": str(checked.frame["date"].iloc[-1])})
    export = os.getenv("MANIFEST_EXPORT_PATH")
    current = Registry(s.model_dir).current_manifest()
    if export and current:
        Path(export).parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(Path(export), current)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
