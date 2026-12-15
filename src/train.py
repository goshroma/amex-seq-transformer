import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import SeqDataset
from .metrics import evaluate
from .models import build_model

DEFAULT_CFG = {
    "model": "transformer",
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 3,
    "d_ff": 128,
    "dropout": 0.1,
    "norm": "pre",
    "pos": "learned",
    "init": "xavier",
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 0.01,
    "warmup_frac": 0.05,
    "epochs": 20,
    "batch_size": 256,
    "grad_clip": 1.0,
    "patience": 4,
    "seed": 0,
}


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_optimizer(model, cfg):
    name = cfg["optimizer"]
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.dim() < 2 or "embed.cats" in n or n.endswith("pe") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"])


def make_scheduler(opt, total_steps, warmup_frac):
    warmup = max(1, int(total_steps * warmup_frac)) if warmup_frac > 0 else 0

    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def grad_norms_by_group(model):
    groups = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        parts = n.split(".")
        key = ".".join(parts[:2]) if parts[0] == "blocks" else parts[0]
        groups[key] = groups.get(key, 0.0) + p.grad.detach().pow(2).sum().item()
    return {k: math.sqrt(v) for k, v in groups.items()}


@torch.no_grad()
def predict(model, data, device, batch_size=1024):
    model.eval()
    loader = DataLoader(SeqDataset(data), batch_size=batch_size)
    out = []
    for xn, xc, m, _ in loader:
        out.append(torch.sigmoid(model(xn.to(device), xc.to(device), m.to(device))).float().cpu())
    return torch.cat(out).numpy()


def train(cfg, train_data, val_data, device=None, verbose=True):
    cfg = {**DEFAULT_CFG, **cfg}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    if len(train_data) < cfg["batch_size"]:
        raise ValueError(f"train split has {len(train_data)} customers, fewer than batch_size={cfg['batch_size']}; "
                         "lower batch_size or use more customers")
    model = build_model(cfg, train_data.x_num.shape[-1], train_data.cat_cardinalities).to(device)
    loader = DataLoader(SeqDataset(train_data), batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    opt = make_optimizer(model, cfg)
    sched = make_scheduler(opt, cfg["epochs"] * len(loader), cfg["warmup_frac"])
    loss_fn = nn.BCEWithLogitsLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history = []
    best_auc, best_state, bad_epochs, diverged_epoch = -1.0, None, 0, None
    for epoch in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        losses, norms, diverged = [], [], False
        for xn, xc, m, y in loader:
            xn, xc, m, y = xn.to(device), xc.to(device), m.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(xn, xc, m), y)
            if not torch.isfinite(loss):
                diverged = True
                break
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norms.append(grad_norms_by_group(model))
            if cfg["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        if diverged:
            history.append({"epoch": epoch, "diverged": True})
            diverged_epoch = epoch
            break
        val = evaluate(val_data.y, predict(model, val_data, device))
        mean_norms = {k: float(np.mean([n[k] for n in norms if k in n])) for k in norms[0]}
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
                        "val": val, "grad_norms": mean_norms, "secs": time.time() - t0})
        if verbose:
            print(f"  ep {epoch:02d} loss {np.mean(losses):.4f} val_auc {val['auc']:.4f} amex {val['amex']:.4f}")
        if val["auc"] > best_auc:
            best_auc, best_state, bad_epochs = val["auc"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, history, {"n_params": n_params, "best_val_auc": best_auc if best_state is not None else float("nan"),
                            "diverged_epoch": diverged_epoch, "has_checkpoint": best_state is not None, "device": device}
