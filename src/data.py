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
    num_cols: list
    cat_cols: list
    cat_cardinalities: list

    def subset(self, idx):
        return SeqData(self.x_num[idx], self.x_cat[idx], self.mask[idx], self.y[idx],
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
    nan_mask = rng.random(x_num.shape) < 0.05
    x_num[nan_mask & mask[..., None]] = 0.0
    return SeqData(x_num, x_cat, mask, y,
                   [f"f{j}" for j in range(n_num)], [f"c{j}" for j in range(n_cat)],
                   [c + 1 for c in cards])


def _length_probs():
    p = np.ones(MAX_LEN)
    p[-1] = 8
    return p / p.sum()


def load_amex(data_dir, n_customers=None, seed=0):
    feats_path = _first_existing(data_dir, ["train.parquet", "train_data.parquet"])
    labels_path = _first_existing(data_dir, ["train_labels.csv"])
    df = pd.read_parquet(feats_path)
    labels = pd.read_csv(labels_path)
    if n_customers is not None:
        keep = labels.sample(n=min(n_customers, len(labels)), random_state=seed)["customer_ID"]
        df = df[df["customer_ID"].isin(set(keep))]
        labels = labels[labels["customer_ID"].isin(set(keep))]
    df["S_2"] = pd.to_datetime(df["S_2"])
    df = df.sort_values(["customer_ID", "S_2"])
    df = df.groupby("customer_ID", sort=False).tail(MAX_LEN)

    cat_cols = [c for c in AMEX_CAT_COLS if c in df.columns]
    num_cols = [c for c in df.columns if c not in cat_cols + ["customer_ID", "S_2", "target"]]

    cat_cards = []
    for c in cat_cols:
        codes = df[c].astype("category").cat.codes.astype(np.int64) + 1
        df[c] = codes
        cat_cards.append(int(codes.max()) + 1)

    num = df[num_cols].astype(np.float32)
    num = num.clip(num.quantile(0.001), num.quantile(0.999), axis=1)
    num = (num - num.mean()) / (num.std() + 1e-6)
    df[num_cols] = num.fillna(0.0).astype(np.float32)

    customers = df["customer_ID"].unique()
    cid_index = pd.Series(np.arange(len(customers)), index=customers)
    n = len(customers)
    row_cust = cid_index[df["customer_ID"].values].values
    lengths = df.groupby("customer_ID", sort=False).size().reindex(customers).values
    pos = df.groupby("customer_ID", sort=False).cumcount().values
    slot = MAX_LEN - lengths[row_cust] + pos

    x_num = np.zeros((n, MAX_LEN, len(num_cols)), dtype=np.float32)
    x_cat = np.zeros((n, MAX_LEN, len(cat_cols)), dtype=np.int64)
    mask = np.zeros((n, MAX_LEN), dtype=bool)
    x_num[row_cust, slot] = df[num_cols].values
    x_cat[row_cust, slot] = df[cat_cols].values
    mask[row_cust, slot] = True
    y = labels.set_index("customer_ID").reindex(customers)["target"].values.astype(np.float32)
    return SeqData(x_num, x_cat, mask, y, num_cols, cat_cols, cat_cards)


def _first_existing(data_dir, names):
    for name in names:
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of {names} found in {data_dir}")


def split(d: SeqData, seed=0):
    idx = np.arange(len(d))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=d.y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=d.y[rest], random_state=seed)
    return d.subset(tr), d.subset(va), d.subset(te)


def get_data(source="synthetic", data_dir="data", n_customers=None, seed=0):
    if source == "synthetic":
        return make_synthetic(n_customers=n_customers or 8000, seed=seed)
    return load_amex(data_dir, n_customers=n_customers, seed=seed)
