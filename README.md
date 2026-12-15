# Sequence Transformers for Credit Default: a from-scratch study

A transformer encoder written from scratch in PyTorch (attention, LayerNorm, positional encodings, training loop) for predicting credit card default from up to 13 monthly statements per customer (AmEx Default Prediction data). It comes with a controlled ablation study of the design choices that make transformers train well, and an attention analysis of which statement months drive the model's risk prediction.

## Research questions

1. Do sequence models (Transformer, GRU) beat gradient boosting on hand-aggregated features for monthly credit statement data?
2. Which transformer design choices matter on small, tabular-sequence financial data: normalization placement, optimizer, warmup, positional encoding, heads, depth, dropout, initialization?
3. Which months does the model attend to when it flags a customer as likely to default?

## What is implemented from scratch

| Component | File |
|---|---|
| Scaled dot-product, multi-head attention with padding masks (numerically stable softmax) | `src/models.py` |
| LayerNorm (verified against `torch.nn.functional.layer_norm`) | `src/models.py` |
| Pre-LN / Post-LN / no-norm transformer blocks with residuals and GELU FFN | `src/models.py` |
| Learned, sinusoidal, or no positional encoding, plus a learned [CLS] token | `src/models.py` |
| Numeric projection plus categorical embeddings per statement | `src/models.py` |
| Training loop: AdamW with decoupled weight decay groups, linear warmup plus cosine decay, gradient clipping, early stopping, mixed precision on GPU, per-layer gradient norm logging, divergence detection | `src/train.py` |
| AmEx competition metric (normalized weighted Gini plus top-4% capture) | `src/metrics.py` |
| XGBoost baseline on aggregated features (mean, std, min, max, last, trend, statement count) | `src/baseline.py` |
| Attention-by-month analysis, training curves, gradient-norm plots | `src/analysis.py` |

`nn.Transformer`, `nn.MultiheadAttention` and `nn.LayerNorm` are not used. Unit tests check the attention module against PyTorch's `scaled_dot_product_attention`, check that padded months cannot change a prediction, and check the metric.

## Ablations

| Group | Variants |
|---|---|
| Normalization | Pre-LN (baseline), Post-LN, none |
| Optimizer | AdamW (baseline), Adam, SGD with momentum |
| Warmup | with and without warmup at a high learning rate |
| Positional encoding | learned (baseline), sinusoidal, none |
| Heads | 1, 4 (baseline), 8 |
| Depth | 1, 3 (baseline), 6 layers |
| Dropout | 0.0, 0.1 (baseline), 0.3 |
| Initialization | Xavier (baseline), PyTorch default |
| Model family | Transformer, GRU, XGBoost |

All runs share the same split, seed and epoch budget. Test metrics are AUC, the AmEx metric and Brier score (calibration).

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m src.run_all --data synthetic --n_customers 6000 --epochs 12
```

### On the real AmEx data (Kaggle notebook with a GPU is easiest)

1. Add the dataset **"AMEX data - integer dtypes - parquet format"** (by raddar) to a Kaggle notebook, or download `train.parquet` and `train_labels.csv` into `data/`.
2. Run:

```bash
python -m src.run_all --data amex --data_dir /kaggle/input/amex-data-integer-dtypes-parquet-format \
    --n_customers 100000 --epochs 20 --batch_size 512 --out results/amex
```

Use `--only normalization positional` to rerun selected groups, and `--n_customers 30000` for a quick pass.

Outputs in the results folder: `RESULTS.md`, `ablations.csv`, `histories.json`, `curves_core.png`, `curves_capacity.png`, `grad_norms_normalization.png`, `attention_by_month.png`, `attention_by_month.csv`, `baseline_transformer.pt`.

## Results

### Real data (AmEx)

To be filled from `results/amex/RESULTS.md` after the run.

### Sanity check on synthetic data with a planted signal

`results/synthetic_sanity_check/` comes from a synthetic generator in which default risk is driven by a shock in the last two statements plus a slow trend. The baseline transformer's [CLS] attention for defaulters concentrates on exactly those two months, which confirms that the attention analysis recovers a known signal before it is applied to real data. These numbers are not results on real data.

![attention](results/synthetic_sanity_check/attention_by_month.png)

## Limitations

- Attention weights are a view into the model, not a causal explanation of the prediction.
- Customers are split at random (stratified by label), not by time.
- One seed per configuration. Small AUC differences between variants should be confirmed with repeated seeds before drawing conclusions.

## Project layout

```
src/data.py       AmEx loader (last 13 statements, right-aligned, masked), synthetic generator, split
src/models.py     from-scratch transformer, GRU
src/train.py      training loop, schedulers, gradient logging
src/baseline.py   XGBoost on aggregated features
src/metrics.py    AUC, AmEx metric, Brier
src/analysis.py   attention analysis, plots, report
src/run_all.py    runs baseline plus every ablation
tests/            unit tests
```
