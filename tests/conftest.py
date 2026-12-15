import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import apply_normalizer, fit_normalizer, make_synthetic


def synthetic(n_customers, seed=0):
    d = make_synthetic(n_customers=n_customers, seed=seed)
    return apply_normalizer(d, fit_normalizer(d))
