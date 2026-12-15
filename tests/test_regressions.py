import numpy as np
import pandas as pd
import pytest
import torch
from conftest import synthetic

from src import train as train_mod
from src.data import MAX_LEN, prepare
from src.metrics import amex_metric, evaluate
from src.models import LayerNorm, SeqGRU, SeqTransformer


def _write_fake_amex(path, n=300, seed=0, outlier_ids=()):
    rng = np.random.default_rng(seed)
    rows = []
    ids = [f"c{i:04d}" for i in range(n)]
    for c in ids:
        for t in range(int(rng.integers(1, MAX_LEN + 1))):
            p2 = rng.normal()
            rows.append({"customer_ID": c, "S_2": f"2017-{t % 12 + 1:02d}-{1 + t // 12:02d}",
                         "P_2": 1e6 if c in outlier_ids else p2,
                         "B_1": rng.normal() if rng.random() > 0.2 else np.nan,
                         "D_63": rng.choice(["CO", "CR", "CL"]), "B_30": rng.choice([0.0, 1.0, np.nan])})
    pd.DataFrame(rows).to_parquet(path / "train.parquet")
    pd.DataFrame({"customer_ID": ids, "target": (rng.random(n) < 0.3).astype(int)}).to_csv(
        path / "train_labels.csv", index=False)


def test_xavier_init_keeps_padding_embedding_at_zero():
    d = synthetic(10)
    model = SeqTransformer(d.x_num.shape[-1], d.cat_cardinalities, init="xavier")
    for emb in model.embed.cats:
        assert torch.all(emb.weight[0] == 0)


def test_gru_prediction_ignores_padding_steps():
    torch.manual_seed(0)
    d = synthetic(40, seed=3)
    model = SeqGRU(d.x_num.shape[-1], d.cat_cardinalities, dropout=0.0).eval()
    i = int(np.where(d.mask.sum(1) <= 6)[0][0])
    L = int(d.mask[i].sum())
    xn, xc, m = (torch.from_numpy(a[i:i + 1]) for a in (d.x_num, d.x_cat, d.mask))
    padded = model(xn, xc, m)
    unpadded = model(xn[:, -L:], xc[:, -L:], m[:, -L:])
    assert torch.allclose(padded, unpadded, atol=1e-5)


def test_normalization_is_fit_on_train_split_only(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    _write_fake_amex(a)
    tr, _, te = prepare("amex", str(a))
    victim = te.ids[0]
    b.mkdir()
    _write_fake_amex(b, outlier_ids={victim})
    tr2, _, _ = prepare("amex", str(b))
    assert list(tr.ids) == list(tr2.ids)
    np.testing.assert_allclose(tr.x_num, tr2.x_num, atol=1e-6)


def test_train_split_is_standardized_over_real_months(tmp_path):
    _write_fake_amex(tmp_path)
    tr, _, _ = prepare("amex", str(tmp_path))
    vals = tr.x_num[tr.mask]
    assert np.all(np.isfinite(vals))
    assert abs(vals[:, tr.num_cols.index("P_2")].mean()) < 0.05
    assert np.all(tr.x_num[~tr.mask] == 0)


def test_amex_loader_rejects_customers_without_labels(tmp_path):
    _write_fake_amex(tmp_path)
    labels = pd.read_csv(tmp_path / "train_labels.csv").iloc[5:]
    labels.to_csv(tmp_path / "train_labels.csv", index=False)
    with pytest.raises(ValueError, match="label"):
        prepare("amex", str(tmp_path))


def test_layernorm_is_stable_in_float16():
    x = (torch.randn(8, 13, 64) * 300).half()
    ours = LayerNorm(64).half()(x)
    ref = torch.nn.functional.layer_norm(x.float(), (64,))
    assert torch.isfinite(ours).all()
    assert torch.allclose(ours.float(), ref, atol=2e-2)


def test_training_on_split_smaller_than_batch_size_raises_clear_error():
    d = synthetic(100)
    with pytest.raises(ValueError, match="batch_size"):
        train_mod.train({"epochs": 1, "batch_size": 256}, d, d, verbose=False)


def test_divergence_keeps_best_checkpoint_and_reports_it(monkeypatch):
    d = synthetic(600)
    real_loss = torch.nn.BCEWithLogitsLoss()
    calls = {"n": 0}

    def flaky_loss(logits, y):
        calls["n"] += 1
        out = real_loss(logits, y)
        return out * float("nan") if calls["n"] > 2 * (600 // 128) else out

    monkeypatch.setattr(train_mod.nn, "BCEWithLogitsLoss", lambda: flaky_loss)
    model, _, info = train_mod.train({"epochs": 5, "batch_size": 128, "d_model": 16, "n_layers": 1,
                                         "d_ff": 32}, d, d, verbose=False)
    assert info["diverged_epoch"] == 2
    assert np.isfinite(info["best_val_auc"])
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_metrics_reject_single_class_labels():
    with pytest.raises(ValueError):
        evaluate(np.zeros(10), np.random.rand(10))
    with pytest.raises(ValueError):
        amex_metric(np.zeros(10), np.random.rand(10))


def test_report_aggregates_seeds_and_counts_divergence(tmp_path):
    from src.analysis import write_report
    rows = [{"group": "baseline", "run": "base", "seed": s, "auc": a, "amex": 0.5, "brier": 0.1, "diverged_epoch": None}
            for s, a in [(0, 0.80), (1, 0.82)]]
    rows += [{"group": "warmup", "run": "no warmup", "seed": 0, "auc": 0.79, "amex": 0.5, "brier": 0.1, "diverged_epoch": 3},
             {"group": "warmup", "run": "no warmup", "seed": 1, "auc": 0.81, "amex": 0.5, "brier": 0.1, "diverged_epoch": None}]
    write_report(rows, {"data": "t", "n_customers": 1, "device": "cpu", "seeds": [0, 1]}, tmp_path)
    text = (tmp_path / "RESULTS.md").read_text()
    assert "0.8100 ± 0.0141" in text
    assert "| -0.0100 |" in text
    assert "1/2 |" in text
