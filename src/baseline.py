import numpy as np
import xgboost as xgb

from .metrics import evaluate


def aggregate(d):
    m = d.mask[..., None].astype(np.float32)
    count = m.sum(1).clip(min=1)
    x = d.x_num
    mean = (x * m).sum(1) / count
    std = np.sqrt((((x - mean[:, None]) ** 2) * m).sum(1) / count)
    big = np.where(m > 0, x, np.inf)
    small = np.where(m > 0, x, -np.inf)
    mn = big.min(1)
    mx = small.max(1)
    last = x[:, -1]
    first_idx = d.mask.argmax(1)
    first = x[np.arange(len(x)), first_idx]
    cat_last = d.x_cat[:, -1].astype(np.float32)
    n_statements = d.mask.sum(1, keepdims=True).astype(np.float32)
    return np.concatenate([mean, std, mn, mx, last, last - first, cat_last, n_statements], 1)


def run_xgboost(train, val, test, seed=0):
    model = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, subsample=0.8,
                              colsample_bytree=0.5, eval_metric="auc", early_stopping_rounds=100,
                              tree_method="hist", random_state=seed, n_jobs=-1)
    model.fit(aggregate(train), train.y, eval_set=[(aggregate(val), val.y)], verbose=False)
    prob = model.predict_proba(aggregate(test))[:, 1]
    return evaluate(test.y, prob), model
