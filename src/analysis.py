import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import MAX_LEN, SeqDataset


@torch.no_grad()
def attention_by_month(model, data, device, batch_size=512):
    model.eval()
    loader = DataLoader(SeqDataset(data), batch_size=batch_size)
    per_layer = None
    for xn, xc, m, _ in loader:
        _, attns = model(xn.to(device), xc.to(device), m.to(device), return_attn=True)
        cls_rows = [a[:, :, 0, 1:].mean(1).cpu().numpy() for a in attns]
        per_layer = cls_rows if per_layer is None else [np.concatenate([p, c]) for p, c in zip(per_layer, cls_rows)]
    full = data.mask.all(1)
    months = [f"t-{MAX_LEN - 1 - i}" if i < MAX_LEN - 1 else "latest" for i in range(MAX_LEN)]
    rows = []
    for layer, a in enumerate(per_layer):
        for label in (0, 1):
            sel = full & (data.y == label)
            if sel.sum() == 0:
                continue
            for j, w in enumerate(a[sel].mean(0)):
                rows.append({"layer": layer, "target": label, "month": months[j], "position": j, "attention": float(w)})
    return pd.DataFrame(rows)


def plot_attention(df, path):
    layers = sorted(df["layer"].unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, layer in zip(axes, layers):
        sub = df[df["layer"] == layer]
        for label, color, name in [(0, "#4C78A8", "No default"), (1, "#E45756", "Default")]:
            s = sub[sub["target"] == label].sort_values("position")
            ax.plot(s["position"], s["attention"], marker="o", color=color, label=name, linewidth=1.8)
        ax.set_title(f"Layer {layer + 1}: [CLS] attention")
        ax.set_xticks(range(MAX_LEN))
        ax.set_xticklabels([str(p - MAX_LEN + 1) for p in range(MAX_LEN)], fontsize=8)
        ax.set_xlabel("Statement month (0 = latest)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean attention weight")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(histories, groups, path):
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (title, names) in zip(axes, groups.items()):
        for name in names:
            h = [e for e in histories.get(name, []) if "val" in e]
            if h:
                ax.plot([e["epoch"] for e in h], [e["val"]["auc"] for e in h], marker=".", label=name)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Validation AUC")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_grad_norms(histories, names, path):
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        h = [e for e in histories.get(name, []) if "grad_norms" in e]
        if not h:
            continue
        keys = [k for k in h[0]["grad_norms"] if k.startswith("blocks") or k in ("embed", "head")]
        for k in keys:
            ax.plot([e["epoch"] for e in h], [e["grad_norms"].get(k, np.nan) for e in h], label=k)
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean grad norm (log)")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(results, meta, out_dir):
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, "ablations.csv"), index=False)
    lines = [f"# Results ({meta['data']}, {meta['n_customers']} customers, device {meta['device']})", ""]
    lines.append("| Group | Run | Test AUC | AmEx metric | Brier | Params | Epochs |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in results:
        lines.append(f"| {r['group']} | {r['run']} | {r['auc']:.4f} | {r['amex']:.4f} | {r['brier']:.4f} | "
                     f"{r.get('n_params', '')} | {r.get('epochs', '')} |")
    with open(os.path.join(out_dir, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
