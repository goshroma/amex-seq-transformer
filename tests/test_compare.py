import subprocess
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from src.compare import fast_auc, paired_bootstrap


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(float)
    signal = y + rng.normal(scale=1.0, size=n)
    return y, signal, rng


def test_fast_auc_matches_sklearn_including_ties():
    y, s, _ = _data()
    assert np.isclose(fast_auc(y, s), roc_auc_score(y, s))
    rounded = np.round(s, 1)
    assert np.isclose(fast_auc(y, rounded), roc_auc_score(y, rounded))


def test_identical_models_give_zero_difference():
    y, s, _ = _data()
    r = paired_bootstrap(y, [s], [s.copy()], n_boot=200)
    assert r["delta"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0


def test_small_real_gain_is_detected_and_pairing_tightens_interval():
    y, s, rng = _data()
    shared_noise = rng.normal(scale=0.6, size=len(y))
    base = s + shared_noise
    better = s + 0.8 * shared_noise
    r = paired_bootstrap(y, [base], [better], n_boot=500)
    assert r["delta"] > 0 and r["ci_lo"] > 0
    assert r["paired_se"] < r["unpaired_se"] / 2


def test_bootstrap_is_deterministic_for_a_seed():
    y, s, rng = _data()
    other = s + rng.normal(scale=0.3, size=len(y))
    assert paired_bootstrap(y, [s], [other], n_boot=100, seed=7) == paired_bootstrap(y, [s], [other], n_boot=100, seed=7)


def test_run_all_saves_predictions_and_writes_comparison(tmp_path):
    out = tmp_path / "res"
    cmd = [sys.executable, "-m", "src.run_all", "--data", "synthetic", "--n_customers", "800", "--epochs", "1",
           "--batch_size", "128", "--only", "normalization", "--skip_xgb", "--n_boot", "50", "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    preds = np.load(out / "test_preds.npz")
    assert preds["preds"].shape == (3, len(preds["y"]))
    text = (out / "COMPARISON.md").read_text()
    assert "post-LN" in text and "no LayerNorm" in text
