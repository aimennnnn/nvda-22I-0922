"""Features and labels. Every feature for day t uses only rows up to and including t."""
import numpy as np
import pandas as pd

FEATURES = ["ret1", "ret2", "ret5", "ret10", "vol5", "vol20", "vol_ratio",
            "range", "gap", "pos20", "ma20_gap", "volume_rel"]
WARMUP = 21          # rows needed before the 20-session features exist


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """One row of features per bar. Early rows are NaN until enough history exists."""
    close, high, low = frame["close"], frame["high"], frame["low"]
    ret1 = close.pct_change()
    out = pd.DataFrame(index=frame.index)
    out["ret1"] = ret1
    out["ret2"] = close.pct_change(2)
    out["ret5"] = close.pct_change(5)
    out["ret10"] = close.pct_change(10)
    out["vol5"] = ret1.rolling(5).std()
    out["vol20"] = ret1.rolling(20).std()
    out["vol_ratio"] = out["vol5"] / out["vol20"]
    out["range"] = (high - low) / close
    out["gap"] = frame["open"] / close.shift(1) - 1
    lo20, hi20 = low.rolling(20).min(), high.rolling(20).max()
    out["pos20"] = (close - lo20) / (hi20 - lo20)
    out["ma20_gap"] = close / close.rolling(20).mean() - 1
    vol = frame["volume"].astype(float)
    out["volume_rel"] = np.log((vol + 1) / (vol.rolling(20).mean() + 1))
    return out.replace([np.inf, -np.inf], np.nan)[FEATURES]


def build_labels(frame: pd.DataFrame) -> pd.Series:
    """1 if the NEXT session closes higher, else 0 (ties are DOWN). Last row has no label."""
    nxt = frame["close"].shift(-1)
    label = (nxt > frame["close"]).astype(float)
    label[nxt.isna()] = np.nan
    return label
