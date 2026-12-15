import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

MAX_LEN = 13
AMEX_CAT_COLS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126", "D_63", "D_64", "D_66", "D_68"]


@dataclass
class SeqData:
    x_num: np.ndarray
    x_cat: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    num_cols: list
    cat_cols: list
    cat_cardinalities: list

    def subset(self, idx):
        return SeqData(self.x_num[idx], self.x_cat[idx], self.mask[idx], self.y[idx], self.ids[idx],
                       self.num_cols, self.cat_cols, self.cat_cardinalities)

    def with_num(self, x_num):
        return SeqData(x_num, self.x_cat, self.mask, self.y, self.ids,
                       self.num_cols, self.cat_cols, self.cat_cardinalities)

    def __len__(self):
        return len(self.y)


class SeqDataset(Dataset):
    def __init__(self, d: SeqData):
        self.x_num = torch.from_numpy(d.x_num)
        self.x_cat = torch.from_numpy(d.x_cat)
        self.mask = torch.from_numpy(d.mask)
        self.y = torch.from_numpy(d.y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x_num[i], self.x_cat[i], self.mask[i], self.y[i]


def make_synthetic(n_customers=8000, n_num=24, n_cat=3, seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.choice(np.arange(1, MAX_LEN + 1), size=n_customers, p=_length_probs())
    x_num = np.zeros((n_customers, MAX_LEN, n_num), dtype=np.float32)
    x_cat = np.zeros((n_customers, MAX_LEN, n_cat), dtype=np.int64)
    mask = np.zeros((n_customers, MAX_LEN), dtype=bool)
    base = rng.normal(size=(n_customers, n_num))
    drift = rng.normal(scale=0.15, size=(n_customers, n_num))
    shock = rng.random(n_customers) < 0.3
    cards = [4, 6, 3][:n_cat] + [5] * max(0, n_cat - 3)
    logits = np.zeros(n_customers)
    for i in range(n_customers):
        L = lengths[i]
        t = np.arange(L)
        seq = base[i] + drift[i] * t[:, None] + rng.normal(scale=0.5, size=(L, n_num))
        if shock[i] and L >= 3:
            seq[-2:, 0] += 2.5
            seq[-2:, 1] -= 2.0
        x_num[i, MAX_LEN - L:] = seq
        mask[i, MAX_LEN - L:] = True
        for c in range(n_cat):
            x_cat[i, MAX_LEN - L:, c] = rng.integers(1, cards[c] + 1, size=L)
        recent = seq[-2:].mean(0)
        early = seq[:2].mean(0)
        logits[i] = 1.2 * recent[0] - 0.9 * recent[1] + 0.8 * (recent[2] - early[2]) + 0.4 * (x_cat[i, -1, 0] == 2) - 1.3
    y = (rng.random(n_customers) < 1 / (1 + np.exp(-logits))).astype(np.float32)
    missing = (rng.random(x_num.shape) < 0.05) & mask[..., None]
    x_num[missing] = np.nan
    return SeqData(x_num, x_cat, mask, y, np.array([f"s{i:06d}" for i in range(n_customers)]),
                   [f"f{j}" for j in range(n_num)], [f"c{j}" for j in range(n_cat)],
                   [c + 1 for c in cards])


def _length_probs():
    p = np.ones(MAX_LEN)
    p[-1] = 8
    return p / p.sum()


def load_amex(data_dir, n_customers=None, seed=0):
    feats_path = _first_existing(data_dir, ["train.parquet", "train_data.parquet"])
    labels = pd.read_csv(_first_existing(data_dir, ["train_labels.csv"]))
    if n_customers is not None and n_customers < len(labels):
        labels = labels.sample(n=n_customers, random_state=seed)
        df = pd.read_parquet(feats_path, filters=[("customer_ID", "in", list(labels["customer_ID"]))])
    else:
        df = pd.read_parquet(feats_path)

    df["S_2"] = pd.to_datetime(df["S_2"])
    df = df.sort_values(["customer_ID", "S_2"])
    df = df.groupby("customer_ID", sort=False).tail(MAX_LEN)

    customers = df["customer_ID"].unique()
    y = labels.set_index("customer_ID")["target"].reindex(customers)
    if y.isna().any():
        missing = y[y.isna()].index[:3].tolist()
        raise ValueError(f"{int(y.isna().sum())} customers have statements but no label, e.g. {missing}")

    cat_cols = [c for c in AMEX_CAT_COLS if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols + ["customer_ID", "S_2", "target"]]

    cat_cards = []
    for c in cat_cols:
        codes = df[c].astype("category").cat.codes.astype(np.int64) + 1
        df[c] = codes
        cat_cards.append(int(codes.max()) + 1)

    n = len(customers)
    row_cust = pd.Series(np.arange(n), index=customers)[df["customer_ID"].values].values
    lengths = df.groupby("customer_ID", sort=False).size().reindex(customers).values
    pos = df.groupby("customer_ID", sort=False).cumcount().values
    slot = MAX_LEN - lengths[row_cust] + pos

    x_num = np.zeros((n, MAX_LEN, len(num_cols)), dtype=np.float32)
    x_cat = np.zeros((n, MAX_LEN, len(cat_cols)), dtype=np.int64)
    mask = np.zeros((n, MAX_LEN), dtype=bool)
    x_num[row_cust, slot] = df[num_cols].to_numpy(dtype=np.float32, na_value=np.nan)
    x_cat[row_cust, slot] = df[cat_cols].values
    mask[row_cust, slot] = True
    return SeqData(x_num, x_cat, mask, y.values.astype(np.float32), np.asarray(customers),
                   num_cols, cat_cols, cat_cards)


def _first_existing(data_dir, names):
    for name in names:
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of {names} found in {data_dir}")


def fit_normalizer(train: SeqData):
    rows = train.x_num[train.mask]
    lo = np.nanquantile(rows, 0.001, axis=0)
    hi = np.nanquantile(rows, 0.999, axis=0)
    clipped = np.clip(rows, lo, hi)
    mean = np.nanmean(clipped, axis=0)
    std = np.nanstd(clipped, axis=0)
    all_nan = np.isnan(mean)
    return {"lo": np.where(all_nan, 0, lo), "hi": np.where(all_nan, 0, hi),
            "mean": np.where(all_nan, 0, mean), "std": np.where(all_nan, 1, std) + 1e-6}


def apply_normalizer(d: SeqData, stats):
    x = (np.clip(d.x_num, stats["lo"], stats["hi"]) - stats["mean"]) / stats["std"]
    x = np.nan_to_num(x, nan=0.0).astype(np.float32)
    x[~d.mask] = 0.0
    return d.with_num(x)


def split(d: SeqData, seed=0):
    idx = np.arange(len(d))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=d.y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=d.y[rest], random_state=seed)
    return d.subset(tr), d.subset(va), d.subset(te)


def prepare(source="synthetic", data_dir="data", n_customers=None, seed=0):
    if source == "synthetic":
        raw = make_synthetic(n_customers=n_customers or 8000, seed=seed)
    else:
        raw = load_amex(data_dir, n_customers=n_customers, seed=seed)
    tr, va, te = split(raw, seed=seed)
    stats = fit_normalizer(tr)
    return apply_normalizer(tr, stats), apply_normalizer(va, stats), apply_normalizer(te, stats)
