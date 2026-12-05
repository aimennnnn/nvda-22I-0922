"""Model promotion, rejection, fallback and rollback."""
import numpy as np

from nvda import model as M
from nvda.registry import Registry
from nvda.train import run_training

DATA = {"path": "test", "sha256": "0" * 64, "dvc_md5": None}


def test_probabilities_are_valid(frame):
    X, y, rows = M.training_table(frame)
    p = M.fit(X, y, rows, "logreg").predict_proba_up(X.iloc[rows])
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def test_gate_passes_good_candidate_and_fails_bad_one():
    good = {"brier": 0.245, "baseline_brier": 0.250}
    bad = {"brier": 0.300, "baseline_brier": 0.250}
    assert M.quality_gate(good, None)["passed"]
    assert not M.quality_gate(bad, None)["passed"]
    assert not M.quality_gate(good, {"brier": 0.200})["passed"]     # worse than incumbent


def test_first_training_promotes_and_model_reloads(frame, tmp_path):
    reg = Registry(str(tmp_path))
    result = run_training(frame, reg, trigger="initial", data_version=DATA)
    assert result["outcome"] == "promoted"
    model, manifest = Registry(str(tmp_path)).load_current()        # fresh object = reload
    assert manifest["model_version"] == "nvda-v1" and len(manifest["model_sha256"]) == 64
    assert manifest["trained_through"] <= frame["date"].iloc[-1]
    assert model.predict_proba_up(M.build_features(frame).iloc[[-1]]).shape == (1,)


def test_bad_candidate_is_rejected_and_old_model_keeps_serving(frame, tmp_path):
    reg = Registry(str(tmp_path))
    run_training(frame, reg, trigger="initial", data_version=DATA)
    result = run_training(frame, reg, trigger="demo", data_version=DATA, family="overfit_demo")
    assert result["outcome"] == "rejected"
    assert reg.pointer()["version"] == "nvda-v1"                    # fallback: v1 still serving
    assert [h["decision"] for h in reg.history()] == ["PROMOTE", "REJECT"]


def test_too_little_data_blocks_training(frame, tmp_path):
    result = run_training(frame.iloc[:200], Registry(str(tmp_path)), trigger="t", data_version=DATA)
    assert result["outcome"] == "blocked" and Registry(str(tmp_path)).pointer() == {}


def test_rollback_returns_to_previous_version(frame, tmp_path):
    reg = Registry(str(tmp_path))
    run_training(frame, reg, trigger="a", data_version=DATA)
    reg.promote(reg.save_candidate(reg.load("nvda-v1"), {})["model_version"], {"trigger": "b"})
    assert reg.pointer()["version"] == "nvda-v2"
    assert reg.rollback() == "nvda-v1" and reg.pointer()["version"] == "nvda-v1"
