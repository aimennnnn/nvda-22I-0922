"""Frozen decision criteria. These are code, not environment settings, on purpose:
the brief says runtime configuration must not override them during replay.
The reasons for each number are in DECISIONS.md.
"""

# ---- model ----
FAMILIES = ["logreg", "hgb"]     # candidates compared at every training
LOGREG_C = 0.05                  # strong regularisation: daily direction is very noisy
SHRINK = 0.5                     # pull probabilities halfway to the long-run UP rate
PROB_FLOOR, PROB_CEIL = 0.02, 0.98
MIN_TRAIN_ROWS = 250             # about one trading year of labelled sessions
MAX_TRAIN_ROWS = 750             # matches the largest snapshot the API returns by default

# ---- evaluation ----
WALK_FORWARD_ROWS = 250          # most recent labelled sessions used for walk-forward
WALK_FORWARD_STEP = 25
HOLDOUT_ROWS = 120               # most recent labelled sessions, used only by the gate
BASELINE_WINDOW = 60             # instructor baseline: UP fraction of last 60 labels
BASELINE_CLIP = (0.05, 0.95)

# ---- quality gate (candidate must pass ALL) ----
GATE_BASELINE_TOLERANCE = 0.005  # candidate Brier <= baseline Brier + this
GATE_INCUMBENT_TOLERANCE = 0.002 # candidate Brier <= incumbent Brier + this

# ---- data drift (KS statistic: recent window vs the data the model was trained on) ----
DRIFT_WINDOW = 15                # most recent valid sessions
DRIFT_REFERENCE = 250            # sessions before the window, not later than the training cutoff
DRIFT_MIN_REFERENCE = 100
DRIFT_THRESHOLDS = {             # calibrated on the development data, see DECISIONS.md
    "ret1": 0.50,                # daily return (price behaviour)
    "range": 0.65,               # (high - low) / close (volatility)
    "log_volume": 0.80,          # log of shares traded (volume)
}

# ---- performance drift (our matured predictions vs the baseline on the same days) ----
PERF_WINDOW = 20
PERF_MIN_LABELS = 15
PERF_BRIER_MARGIN = 0.03         # alert if our mean Brier > baseline mean Brier + this

# ---- retraining ----
RETRAIN_COOLDOWN_EVENTS = 10     # if drift persists, retrain again after this many events
