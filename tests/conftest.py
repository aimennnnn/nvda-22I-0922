import numpy as np
import pandas as pd
import pytest


def make_frame(n=520, seed=3, start="2015-01-01"):
    """Synthetic valid bars (random walk). No real market data is needed for tests."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.integers(5_000_000, 20_000_000, n)})


@pytest.fixture
def frame():
    return make_frame()


def frame_to_bars(frame):
    return [{"date": r.date, "open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": int(r.volume)} for r in frame.itertuples()]
