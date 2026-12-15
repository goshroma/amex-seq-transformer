import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def amex_metric(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    def top_four(y, p):
        order = np.argsort(-p)
        y = y[order]
        w = np.where(y == 0, 20.0, 1.0)
        cut = np.cumsum(w) <= 0.04 * w.sum()
        return y[cut].sum() / y.sum()

    def weighted_gini(y, p):
        order = np.argsort(-p)
        y = y[order]
        w = np.where(y == 0, 20.0, 1.0)
        random = np.cumsum(w / w.sum())
        lorentz = np.cumsum(y * w) / (y * w).sum()
        return ((lorentz - random) * w).sum()

    g = weighted_gini(y_true, y_pred) / weighted_gini(y_true, y_true)
    return 0.5 * (g + top_four(y_true, y_pred))


def evaluate(y_true, y_prob):
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "amex": float(amex_metric(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }
