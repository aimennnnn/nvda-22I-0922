"""Model, evaluation and quality gate. Everything here is chronological (no shuffling)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import policy
from .features import FEATURES, build_features, build_labels


class DirectionModel:
    """A fitted classifier plus the shrink step that keeps probabilities modest."""

    def __init__(self, estimator, base_rate: float, shrink: float, family: str):
        self.estimator = estimator
        self.base_rate = float(base_rate)
        self.shrink = float(shrink)
        self.family = family
        self.features = list(FEATURES)

    def predict_proba_up(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict_proba(X[self.features])[:, 1]
        p = self.base_rate + self.shrink * (raw - self.base_rate)
        return np.clip(p, policy.PROB_FLOOR, policy.PROB_CEIL)


def make_estimator(family: str):
    if family == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=policy.LOGREG_C, max_iter=1000))
    if family == "hgb":
        return HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.05,
                                              random_state=0)
    if family == "overfit_demo":      # deliberately weak; only used to demonstrate rejection
        return HistGradientBoostingClassifier(max_depth=None, max_iter=400, learning_rate=0.3,
                                              min_samples_leaf=1, random_state=0)
    raise ValueError(f"unknown model family: {family}")


def training_table(frame: pd.DataFrame):
    """Rows that have complete features AND a known label. Returns X, y, row positions."""
    X, y = build_features(frame), build_labels(frame)
    usable = (X.notna().all(axis=1) & y.notna()).to_numpy()
    rows = np.flatnonzero(usable)
    return X, y, rows


def fit(X, y, rows, family: str) -> DirectionModel:
    shrink = 1.0 if family == "overfit_demo" else policy.SHRINK
    est = make_estimator(family).fit(X.iloc[rows], y.iloc[rows].astype(int))
    return DirectionModel(est, base_rate=y.iloc[rows].mean(), shrink=shrink, family=family)


def baseline_prob(y: pd.Series, row: int) -> float:
    """Instructor baseline at `row`: UP fraction of the last 60 labels already known.
    The label of row j needs the close of row j+1, so at `row` only rows < row are known."""
    known = y.iloc[max(0, row - policy.BASELINE_WINDOW):row].dropna()
    p = known.mean() if len(known) else 0.5
    return float(np.clip(p, *policy.BASELINE_CLIP))


def score(p: np.ndarray, base: np.ndarray, y: np.ndarray) -> dict:
    brier = float(np.mean((p - y) ** 2))
    base_brier = float(np.mean((base - y) ** 2))
    pred = (p > 0.5).astype(int)
    out = {"n": int(len(y)), "brier": brier, "baseline_brier": base_brier,
           "skill": float(1 - brier / base_brier) if base_brier > 0 else 0.0,
           "accuracy": float(np.mean(pred == y)), "up_fraction": float(np.mean(y))}
    if len(set(y.tolist())) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
    return out


def walk_forward(X, y, rows, family: str) -> dict:
    """Train on the past, predict the next block, move forward, repeat."""
    test_rows = rows[-policy.WALK_FORWARD_ROWS:]
    P, B, Y = [], [], []
    for start in range(0, len(test_rows), policy.WALK_FORWARD_STEP):
        block = test_rows[start:start + policy.WALK_FORWARD_STEP]
        train = rows[rows < block[0]][-policy.MAX_TRAIN_ROWS:]
        if len(train) < policy.MIN_TRAIN_ROWS // 2:
            continue
        model = fit(X, y, train, family)
        P.extend(model.predict_proba_up(X.iloc[block]))
        B.extend(baseline_prob(y, r) for r in block)
        Y.extend(y.iloc[block])
    if not Y:
        return {"n": 0}
    return score(np.array(P), np.array(B), np.array(Y))


def holdout_split(rows):
    return rows[:-policy.HOLDOUT_ROWS][-policy.MAX_TRAIN_ROWS:], rows[-policy.HOLDOUT_ROWS:]


def evaluate_on(model: DirectionModel, X, y, test_rows) -> dict:
    p = model.predict_proba_up(X.iloc[test_rows])
    base = np.array([baseline_prob(y, r) for r in test_rows])
    return score(p, base, y.iloc[test_rows].to_numpy())


def quality_gate(candidate: dict, incumbent: dict | None) -> dict:
    """Fixed, measurable checks. A candidate is deployed only if every check passes."""
    checks = [{
        "name": "not_worse_than_baseline",
        "value": candidate["brier"],
        "limit": candidate["baseline_brier"] + policy.GATE_BASELINE_TOLERANCE,
        "passed": candidate["brier"] <= candidate["baseline_brier"] + policy.GATE_BASELINE_TOLERANCE,
    }]
    if incumbent is not None:
        checks.append({
            "name": "not_worse_than_incumbent",
            "value": candidate["brier"],
            "limit": incumbent["brier"] + policy.GATE_INCUMBENT_TOLERANCE,
            "passed": candidate["brier"] <= incumbent["brier"] + policy.GATE_INCUMBENT_TOLERANCE,
        })
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
