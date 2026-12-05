"""Date and label leakage tests: nothing from the future may reach a feature or a fit."""
import numpy as np

from nvda import model as M
from nvda.features import build_features, build_labels


def test_features_do_not_change_when_the_future_changes(frame):
    t = 300
    before = build_features(frame).iloc[: t + 1].copy()
    changed = frame.copy()
    changed.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0     # rewrite the future
    changed.loc[t + 1:, "volume"] = 1
    after = build_features(changed).iloc[: t + 1]
    assert np.allclose(before.to_numpy(), after.to_numpy(), equal_nan=True)


def test_last_row_has_no_label(frame):
    y = build_labels(frame)
    assert np.isnan(y.iloc[-1]) and not y.iloc[:-1].isna().any()


def test_label_is_next_close_higher_and_ties_are_down(frame):
    f = frame.copy()
    f.loc[11, "close"] = f.loc[10, "close"]          # tie
    y = build_labels(f)
    assert y.iloc[10] == 0.0
    assert y.iloc[20] == float(f.loc[21, "close"] > f.loc[20, "close"])


def test_training_table_never_uses_the_unlabelled_last_row(frame):
    _, _, rows = M.training_table(frame)
    assert rows.max() == len(frame) - 2


def test_baseline_only_uses_labels_already_known(frame):
    y = build_labels(frame)
    changed = y.copy()
    changed.iloc[200:] = 1 - changed.iloc[200:]      # flip everything from row 200 on
    assert M.baseline_prob(y, 200) == M.baseline_prob(changed, 200)


def test_holdout_rows_come_strictly_after_training_rows(frame):
    _, _, rows = M.training_table(frame)
    train, test = M.holdout_split(rows)
    assert train.max() < test.min()
