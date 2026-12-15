import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata


def fast_auc(y, p):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("labels must contain both classes")
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def paired_bootstrap(y, base_preds, other_preds, n_boot=2000, seed=0):
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)

    def mean_auc(preds, idx):
        return np.mean([fast_auc(y[idx], p[idx]) for p in preds])

    full = np.arange(n)
    point = mean_auc(other_preds, full) - mean_auc(base_preds, full)
    deltas = np.empty(n_boot)
    other_aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        a = mean_auc(base_preds, idx)
        o = mean_auc(other_preds, idx)
        deltas[b] = o - a
        other_aucs[b] = o
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return {"delta": float(point), "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p),
            "unpaired_se": float(other_aucs.std(ddof=1)), "paired_se": float(deltas.std(ddof=1))}


def load_predictions(results_dir):
    data = np.load(os.path.join(results_dir, "test_preds.npz"))
    with open(os.path.join(results_dir, "test_preds_runs.json")) as f:
        runs = json.load(f)
    grouped = {}
    for i, r in enumerate(runs):
        grouped.setdefault(r["run"], []).append(data["preds"][i])
    return data["y"], grouped, runs


def compare(results_dir, baseline, n_boot=2000, seed=0):
    y, grouped, runs = load_predictions(results_dir)
    if baseline not in grouped:
        raise ValueError(f"baseline '{baseline}' has no saved predictions")
    order = list(dict.fromkeys(r["run"] for r in runs))
    rows = []
    for name in order:
        if name == baseline:
            continue
        res = paired_bootstrap(y, grouped[baseline], grouped[name], n_boot=n_boot, seed=seed)
        rows.append({"run": name, "n_seeds": len(grouped[name]), **res})
    title = (f"# Paired bootstrap vs baseline ({n_boot} resamples of {len(y)} test customers, "
             f"{int(y.sum())} defaulters)")
    note = (f"Baseline: {baseline}. Each resample draws the same customers for both models, and AUC is "
            "averaged over seeds before taking the difference.")
    lines = [title, "", note, "",
             "| Run | Δ AUC | 95% CI | bootstrap p | z (Δ / SE) | SE of Δ (paired) | SE of AUC alone |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        flag = " *" if r["ci_lo"] > 0 or r["ci_hi"] < 0 else ""
        p_text = f"<{2 / n_boot:.3f}" if r["p"] == 0 else f"{r['p']:.3f}"
        z = abs(r["delta"]) / r["paired_se"] if r["paired_se"] > 0 else float("nan")
        lines.append(f"| {r['run']} | {r['delta']:+.4f}{flag} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
                     f"{p_text} | {z:.1f} | {r['paired_se']:.4f} | {r['unpaired_se']:.4f} |")
    footnote = (f"\\* 95% CI excludes 0. No correction for running {len(rows)} comparisons "
                f"(Bonferroni threshold: p < {0.05 / len(rows):.4f}). With {n_boot} resamples the bootstrap p "
                f"cannot resolve values below {2 / n_boot:.3f}; the z column gives a normal approximation for those.")
    lines += ["", footnote]
    with open(os.path.join(results_dir, "COMPARISON.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return rows


BASELINE = "transformer (pre-LN, learned PE, AdamW, warmup)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    compare(args.results_dir, args.baseline, n_boot=args.n_boot)
    with open(os.path.join(args.results_dir, "COMPARISON.md")) as f:
        print(f.read())


if __name__ == "__main__":
    main()
