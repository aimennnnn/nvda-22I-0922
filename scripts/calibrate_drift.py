"""Measure how often the frozen drift thresholds fire on normal development data
(false alarms) and how fast they catch a simulated shift. Output: evidence/drift_calibration.json

Run:  python scripts/calibrate_drift.py data/nvda.csv
"""
import json
import sys

import numpy as np

from nvda import policy
from nvda.data import load_csv_bars, validate_bars
from nvda.drift import check_data_drift


def shifted(frame, days, vol=1.0, volume=1.0):
    g = frame.copy()
    t0 = len(g) - days
    if vol != 1.0:
        r = g["close"].pct_change().fillna(0).to_numpy().copy()
        r[t0:] *= vol
        k = g["close"].iloc[0] * np.cumprod(1 + r) / g["close"].to_numpy()
        mid, half = (g["high"] + g["low"]) / 2 * k, (g["high"] - g["low"]) / 2 * k
        half[t0:] *= vol
        for col in ("open", "close"):
            g[col] = g[col].to_numpy() * k
        g["high"] = np.maximum(mid + half, g[["open", "close"]].max(axis=1))
        g["low"] = np.minimum(mid - half, g[["open", "close"]].min(axis=1))
    g.loc[t0:, "volume"] = (g["volume"][t0:] * volume).astype("int64")
    return g


def main(path):
    frame = validate_bars(load_csv_bars(path)).frame
    start = policy.DRIFT_REFERENCE + policy.DRIFT_WINDOW + 5
    flags = [check_data_drift(frame.iloc[:t], None)["detected"] for t in range(start, len(frame) + 1)]
    out = {"window": policy.DRIFT_WINDOW, "reference": policy.DRIFT_REFERENCE,
           "thresholds": policy.DRIFT_THRESHOLDS, "days_checked": len(flags),
           "false_alarm_rate_on_dev_data": round(float(np.mean(flags)), 4), "detection": {}}
    for name, kw in {"volatility_x2.5": {"vol": 2.5}, "volume_x3": {"volume": 3.0}}.items():
        out["detection"][name] = next(
            (d for d in range(1, 41) if check_data_drift(shifted(frame, d, **kw), None)["detected"]), None)
    print(json.dumps(out, indent=2))
    json.dump(out, open("evidence/drift_calibration.json", "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/nvda.csv")
