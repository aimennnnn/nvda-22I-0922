"""Drift detection.

Data drift: two-sample Kolmogorov-Smirnov statistic D (the biggest gap between the two
empirical CDFs) between the recent window and the reference period, per monitored series.
Performance drift: our Brier score on matured labels compared with the baseline.
Malformed rows never reach this code: they are removed by validation first.
"""
import numpy as np
import pandas as pd

from . import policy


def ks_statistic(a, b) -> float:
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    both = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, both, side="right") / len(a)
    cdf_b = np.searchsorted(b, both, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def drift_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    out["ret1"] = frame["close"].pct_change()
    out["range"] = (frame["high"] - frame["low"]) / frame["close"]
    out["log_volume"] = np.log(frame["volume"].astype(float) + 1)
    return out


def check_data_drift(frame: pd.DataFrame, trained_through: str | None) -> dict:
    """Compare the last DRIFT_WINDOW sessions with the sessions the model learned from."""
    table = drift_table(frame)
    usable = table.notna().all(axis=1).to_numpy()
    table, dates = table[usable], frame["date"][usable]
    w = policy.DRIFT_WINDOW
    current, before = table.iloc[-w:], table.iloc[:-w]
    if trained_through:
        seen = before[(dates.iloc[:-w] <= trained_through).to_numpy()]
        if len(seen) >= policy.DRIFT_MIN_REFERENCE:      # else fall back to all earlier rows
            before = seen
    reference = before.iloc[-policy.DRIFT_REFERENCE:]
    result = {"window": w, "reference_rows": int(len(reference)), "current_rows": int(len(current)),
              "thresholds": dict(policy.DRIFT_THRESHOLDS), "statistics": {}, "drifted_features": []}
    if len(current) < w or len(reference) < policy.DRIFT_MIN_REFERENCE:
        result.update(status="INSUFFICIENT_DATA", detected=False)
        return result
    for name, limit in policy.DRIFT_THRESHOLDS.items():
        d = ks_statistic(reference[name], current[name])
        result["statistics"][name] = round(d, 4)
        if d > limit:
            result["drifted_features"].append(name)
    result["window_start"] = str(dates.iloc[-w])
    result["window_end"] = str(dates.iloc[-1])
    result["detected"] = bool(result["drifted_features"])
    result["status"] = "DETECTED" if result["detected"] else "OK"
    return result


def check_performance_drift(settled: list) -> dict:
    """`settled` = matured forecasts, oldest first, each with brier and baseline_brier."""
    recent = settled[-policy.PERF_WINDOW:]
    result = {"window": policy.PERF_WINDOW, "matured_labels": len(recent),
              "margin": policy.PERF_BRIER_MARGIN, "detected": False}
    if len(recent) < policy.PERF_MIN_LABELS:
        result["status"] = "INSUFFICIENT_LABELS"
        return result
    ours = float(np.mean([s["brier"] for s in recent]))
    base = float(np.mean([s["baseline_brier"] for s in recent]))
    result.update(model_brier=round(ours, 4), baseline_brier=round(base, 4),
                  threshold=round(base + policy.PERF_BRIER_MARGIN, 4),
                  detected=bool(ours > base + policy.PERF_BRIER_MARGIN))
    result["status"] = "DETECTED" if result["detected"] else "OK"
    return result
