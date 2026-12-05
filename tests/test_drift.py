"""Drift detection: quiet on normal data, fires on a real shift, ignores too little data."""
from conftest import make_frame

from nvda.drift import check_data_drift, check_performance_drift, ks_statistic


def test_ks_statistic_limits():
    assert ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0
    assert ks_statistic([1, 2, 3], [10, 11, 12]) == 1.0


def test_no_drift_on_stable_data():
    result = check_data_drift(make_frame(), None)
    assert result["status"] == "OK" and not result["detected"]


def test_volume_shift_is_detected():
    frame = make_frame()
    frame.loc[len(frame) - 15:, "volume"] *= 5
    result = check_data_drift(frame, None)
    assert result["detected"] and "log_volume" in result["drifted_features"]
    assert result["statistics"]["log_volume"] > result["thresholds"]["log_volume"]


def test_volatility_shift_is_detected():
    frame = make_frame()
    tail = frame.index[-15:]
    mid = (frame.loc[tail, "high"] + frame.loc[tail, "low"]) / 2
    half = (frame.loc[tail, "high"] - frame.loc[tail, "low"]) / 2 * 6
    frame.loc[tail, "high"], frame.loc[tail, "low"] = mid + half, mid - half
    assert "range" in check_data_drift(frame, None)["drifted_features"]


def test_too_little_data_is_not_called_drift():
    result = check_data_drift(make_frame(n=60), None)
    assert result["status"] == "INSUFFICIENT_DATA" and not result["detected"]


def test_performance_drift_needs_enough_labels_and_a_real_gap():
    good = [{"brier": 0.24, "baseline_brier": 0.25}] * 20
    bad = [{"brier": 0.40, "baseline_brier": 0.25}] * 20
    assert not check_performance_drift(good)["detected"]
    assert check_performance_drift(bad)["detected"]
    assert check_performance_drift(bad[:5])["status"] == "INSUFFICIENT_LABELS"
