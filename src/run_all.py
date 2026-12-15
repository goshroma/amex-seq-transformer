import argparse
import json
import os
import time

import numpy as np
import torch

from .analysis import (
    attention_by_month,
    plot_attention,
    plot_curves,
    plot_grad_norms,
    write_report,
)
from .baseline import aggregate, run_xgboost
from .compare import compare
from .data import prepare
from .metrics import evaluate
from .train import predict, train

ABLATIONS = [
    ("baseline", "transformer (pre-LN, learned PE, AdamW, warmup)", {}),
    ("normalization", "post-LN", {"norm": "post"}),
    ("normalization", "no LayerNorm", {"norm": "none"}),
    ("optimizer", "SGD+momentum", {"optimizer": "sgd", "lr": 1e-2}),
    ("optimizer", "Adam", {"optimizer": "adam"}),
    ("warmup", "no warmup, lr 3e-3", {"warmup_frac": 0.0, "lr": 3e-3}),
    ("warmup", "warmup, lr 3e-3", {"lr": 3e-3}),
    ("positional", "sinusoidal PE", {"pos": "sinusoidal"}),
    ("positional", "no PE", {"pos": "none"}),
    ("heads", "1 head", {"n_heads": 1}),
    ("heads", "8 heads", {"n_heads": 8}),
    ("depth", "1 layer", {"n_layers": 1}),
    ("depth", "6 layers", {"n_layers": 6}),
    ("dropout", "dropout 0.0", {"dropout": 0.0}),
    ("dropout", "dropout 0.3", {"dropout": 0.3}),
    ("init", "PyTorch default init", {"init": "default"}),
    ("model", "GRU", {"model": "gru", "n_layers": 2}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "amex"], default="synthetic")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--n_customers", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--only", nargs="*", default=None, help="run only these ablation groups")
    ap.add_argument("--skip_xgb", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="model seeds; the data split stays fixed")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tr, va, te = prepare(args.data, args.data_dir, args.n_customers)
    n_total = len(tr) + len(va) + len(te)
    print(f"data: {len(tr)} train / {len(va)} val / {len(te)} test, {tr.x_num.shape[-1]} numeric, "
          f"{len(tr.cat_cardinalities)} categorical, default rate {tr.y.mean():.3f}, loaded in {time.time() - t0:.0f}s")

    results, histories, preds, pred_runs = [], {}, [], []
    if not args.skip_xgb and (args.only is None or "model" in args.only):
        for seed in args.seeds:
            print(f"[model] XGBoost on aggregated features, seed {seed}")
            m, xgb_model = run_xgboost(tr, va, te, seed=seed)
            preds.append(xgb_model.predict_proba(aggregate(te))[:, 1])
            pred_runs.append({"run": "XGBoost (aggregated)", "seed": seed})
            results.append({"group": "model", "run": "XGBoost (aggregated)", "seed": seed, **m})

    base_model = None
    for group, name, override in ABLATIONS:
        if args.only is not None and group not in args.only and group != "baseline":
            continue
        for seed in args.seeds:
            print(f"[{group}] {name}, seed {seed}")
            cfg = {"epochs": args.epochs, "batch_size": args.batch_size, "seed": seed, **override}
            model, hist, info = train(cfg, tr, va, device)
            histories[f"{name}|seed{seed}"] = hist
            if info["has_checkpoint"]:
                prob = predict(model, te, device)
                metrics = evaluate(te.y, prob)
                preds.append(prob)
                pred_runs.append({"run": name, "seed": seed})
            else:
                metrics = {"auc": float("nan"), "amex": float("nan"), "brier": float("nan")}
            results.append({"group": group, "run": name, "seed": seed, **metrics, "n_params": info["n_params"],
                            "epochs": len([e for e in hist if "val" in e]), "diverged_epoch": info["diverged_epoch"]})
            if group == "baseline" and seed == args.seeds[0]:
                base_model = model

    with open(os.path.join(args.out, "histories.json"), "w") as f:
        json.dump(histories, f)
    np.savez_compressed(os.path.join(args.out, "test_preds.npz"), y=te.y, ids=te.ids,
                        preds=np.stack(preds).astype(np.float32))
    with open(os.path.join(args.out, "test_preds_runs.json"), "w") as f:
        json.dump(pred_runs, f, indent=1)

    first = {k.split("|")[0]: v for k, v in histories.items() if k.endswith(f"|seed{args.seeds[0]}")}
    base = ABLATIONS[0][1]
    groups = {}
    for g, n, _ in ABLATIONS[1:]:
        groups.setdefault(g, [base]).append(n)
    plot_curves(first, {k: v for k, v in groups.items() if k in ("normalization", "optimizer", "warmup", "positional")},
                os.path.join(args.out, "curves_core.png"))
    plot_curves(first, {k: v for k, v in groups.items() if k in ("heads", "depth", "dropout", "init")},
                os.path.join(args.out, "curves_capacity.png"))
    plot_grad_norms(first, [base, "post-LN", "no LayerNorm"], os.path.join(args.out, "grad_norms_normalization.png"))

    if base_model is not None:
        att = attention_by_month(base_model, te, device)
        if att.empty:
            print("no full-length (13-statement) test customers in both classes; skipping attention analysis")
        else:
            att.to_csv(os.path.join(args.out, "attention_by_month.csv"), index=False)
            plot_attention(att, os.path.join(args.out, "attention_by_month.png"))
        torch.save(base_model.state_dict(), os.path.join(args.out, "baseline_transformer.pt"))

    write_report(results, {"data": args.data, "n_customers": n_total, "device": device,
                           "epochs": args.epochs, "seeds": args.seeds, "runtime_min": round((time.time() - t0) / 60, 1)}, args.out)
    with open(os.path.join(args.out, "RESULTS.md")) as f:
        print(f.read())
    if any(r["run"] == ABLATIONS[0][1] for r in pred_runs):
        print("running paired bootstrap against the baseline...")
        compare(args.out, ABLATIONS[0][1], n_boot=args.n_boot)
        with open(os.path.join(args.out, "COMPARISON.md")) as f:
            print(f.read())


if __name__ == "__main__":
    main()
