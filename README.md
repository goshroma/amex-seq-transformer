# Sequence Transformers for Credit Default

A transformer encoder written from scratch in PyTorch to predict credit card default from a customer's last 13 monthly statements (AmEx Default Prediction data), compared against a GRU and an XGBoost baseline, with an ablation study of the transformer's design choices and an analysis of which statement months the model attends to.

I built it to answer three questions:

1. On monthly statement data, does a sequence model beat gradient boosting on hand-aggregated features?
2. Which transformer design choices actually matter at this scale: normalization placement, optimizer, warmup, positional encoding, heads, depth, dropout, initialization?
3. Before flagging a customer as likely to default, which months does the model look at?

## How it works

```
train.parquet + train_labels.csv
  -> load_amex          keep last 13 statements per customer, right-align, build a padding mask
  -> split              stratified 70/15/15 by customer
  -> fit_normalizer     clip to 0.1/99.9 percentiles and standardize, using train rows only
  -> apply_normalizer   same stats on val/test, NaN and padding set to 0
  -> run_all            XGBoost baseline, then every ablation config x every seed
       train()          AdamW, warmup + cosine, grad clipping, early stopping on val AUC
       evaluate()       test AUC, AmEx metric, Brier score
  -> analysis           RESULTS.md, training curves, per-layer gradient norms, attention by month
```

Each customer is a `(13, n_features)` tensor plus a boolean mask. Customers with fewer than 13 statements are left-padded, so the most recent statement is always at index 12. The transformer prepends a learned `[CLS]` token and classifies from its final state.

### Implemented by hand

| Component | Where | Checked by |
|---|---|---|
| Multi-head attention with key padding mask and max-subtracted softmax | `src/models.py` | matches `F.scaled_dot_product_attention` to 1e-5 |
| LayerNorm, with statistics computed in float32 | `src/models.py` | matches `F.layer_norm`, including float16 inputs |
| Pre-LN / Post-LN / no-norm blocks, GELU feed-forward | `src/models.py` | ablation |
| Learned, sinusoidal or no positional encoding | `src/models.py` | ablation |
| Training loop: decoupled weight-decay groups, warmup + cosine, clipping, AMP on GPU, per-layer gradient norms, divergence detection | `src/train.py` | divergence test |
| AmEx competition metric (normalized weighted Gini + top-4% default capture) | `src/metrics.py` | perfect-prediction and random-prediction bounds |

`nn.Transformer`, `nn.MultiheadAttention` and `nn.LayerNorm` are not used. The GRU uses `nn.GRU` with packed sequences, since it is a baseline and not the subject of the study.

### Stack

PyTorch for the models, because writing attention by hand is the point. XGBoost for the baseline, because gradient boosting on aggregates is what usually wins on this kind of data and is the bar a sequence model has to clear. pandas/pyarrow for loading, so the parquet read can filter to a customer sample before anything is in memory. scikit-learn for the split and AUC.

## Setup and running

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m src.run_all --data synthetic --n_customers 6000 --epochs 12 --seeds 0 1
```

Real data, easiest in a Kaggle notebook with a GPU: add the dataset "AMEX data - integer dtypes - parquet format" (raddar), then

```bash
python -m src.run_all --data amex --data_dir /kaggle/input/amex-data-integer-dtypes-parquet-format \
    --n_customers 100000 --epochs 20 --batch_size 512 --seeds 0 1 2 --out results/amex
```

There are no environment variables. Everything is a CLI flag:

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `synthetic` | `synthetic` or `amex` |
| `--data_dir` | `data` | folder with `train.parquet` (or `train_data.parquet`) and `train_labels.csv` |
| `--n_customers` | all | random customer sample, applied inside the parquet read |
| `--epochs`, `--batch_size` | 20, 256 | per run; early stopping uses patience 4 on val AUC |
| `--seeds` | `0` | model seeds; the data split is fixed so only training randomness varies |
| `--only` | all | ablation groups to run, e.g. `--only normalization positional` |
| `--skip_xgb` | off | skip the XGBoost baseline |

Outputs: `RESULTS.md` (mean ± std per configuration and Δ AUC against the baseline), `ablations.csv` (one row per run and seed), `histories.json`, training-curve and gradient-norm plots, `attention_by_month.png/.csv`, and the baseline checkpoint.

## Results

### AmEx data

Not run yet. Will be filled in from `results/amex/RESULTS.md`.

### Synthetic sanity check

`make_synthetic` plants a known signal: default risk comes from a shock in the last two statements, a slow trend in one feature, and one categorical value. The point of this run is to check that the pipeline and the attention analysis recover a signal I put there on purpose. These are not results about credit risk. Full table: [`results/synthetic_sanity_check/RESULTS.md`](results/synthetic_sanity_check/RESULTS.md).

6,000 customers, 12 epochs max, 2 seeds, CPU. What it shows:

- For defaulters, `[CLS]` attention concentrates on months -1 and 0, which is where the planted shock is. Non-defaulters get a much flatter profile. That is the behaviour the attention analysis should find before I trust it on real data.
- Removing positional encoding costs 0.010 AUC (0.9078 to 0.8973). That makes sense: the signal depends on which months the shock falls in, and without positions the model sees a set rather than a sequence.
- SGD with momentum is the clear loser (-0.023 AUC). Post-LN is 0.010 worse than Pre-LN and has the largest spread between seeds.
- XGBoost (0.9105), the transformer (0.9078) and the GRU (0.9153) are within 0.008 of each other. On data this simple, aggregates already capture most of the signal.
- Adam and AdamW give the same numbers to four decimals. At `weight_decay=0.01` the decoupled decay changes each weight by about 1e-5 per step, so this pair doesn't really test weight decay. A larger decay value would be needed for that.
- With two seeds the ± values are rough. Gaps under about 0.005 (heads, depth, warmup) shouldn't be read as effects.

![attention by month](results/synthetic_sanity_check/attention_by_month.png)

### Attention benchmark

`python -m benchmarks.attention_bench` reports the median forward+backward time over 60 iterations of the hand-written attention vs `F.scaled_dot_product_attention` with the same projections. Measured on a 2-thread Intel Xeon @ 2.30GHz CPU with torch 2.15:

| batch | seq | d_model | heads | ours (ms) | SDPA (ms) | ratio |
|---|---|---|---|---|---|---|
| 256 | 14 | 64 | 4 | 9.01 | 8.65 | 1.04x |
| 512 | 14 | 64 | 4 | 16.78 | 16.66 | 1.01x |
| 512 | 14 | 128 | 8 | 36.82 | 39.06 | 0.94x |
| 512 | 128 | 64 | 4 | 1086.11 | 176.78 | 6.14x |

At this project's length of 14 tokens (13 months plus `[CLS]`), the scratch version costs nothing measurable. At length 128 it is 6x slower, because it materializes the full score matrix and runs the masked softmax as separate ops. I haven't measured GPU timings.

## Trade-offs

**Hand-written attention instead of SDPA.** I kept it because it exposes the attention weights directly for the month analysis, and the benchmark shows no cost at length 14. It would be the wrong choice for long sequences.

**Right-aligned padding.** With left padding, index 12 is always the latest statement, so a learned position embedding means "months before the latest" rather than "months since the first record". That fits the question of how recent behaviour drives default. The cost is that the GRU has to re-align each row before packing.

**Normalization fitted after the split.** It costs a second pass over the arrays, but test statistics can't leak into training (see bug 1).

**Fixed split across seeds.** `--seeds` varies initialization, dropout and batch order but not which customers are in test. This isolates training noise. It does not measure sampling noise of the test set, which a bootstrap on the test predictions would.

**Random customer split, not time-based.** The AmEx training file covers one window of statements per customer, so there is no clean out-of-time holdout. Results describe generalization to unseen customers from the same period.

**CLI flags instead of config files.** With a single entry point and one ablation table in `run_all.py`, a config system would add a layer without adding information.

## Bugs hit

All six were found in a review pass after the first working version. Each has a regression test in `tests/test_audit_regressions.py` that fails on the old code.

1. **Test statistics leaked into normalization.** `load_amex` clipped and standardized features using all customers, then the data was split. I found it by changing one test-set customer's `P_2` to 1e6 and checking whether the train arrays changed: they did. Fix: `prepare()` now splits first and `fit_normalizer` uses only masked train rows. Test: `test_normalization_is_fit_on_train_split_only` writes two parquet fixtures that differ only in a test customer and asserts identical train tensors.

2. **Xavier init overwrote the padding embedding.** `xavier_uniform_` was applied to every 2-D weight, including `nn.Embedding` tables, which overwrote row 0 (`padding_idx`). Missing categories in real months map to 0, and `padding_idx` gets no gradient, so they carried a frozen random vector. It also meant the "Xavier vs default init" ablation compared two different input encodings. Fix: re-zero padding rows after init. Test: `test_xavier_init_keeps_padding_embedding_at_zero`.

3. **The GRU ran over padding.** Because sequences are right-aligned, the GRU stepped through the leading zero vectors before reaching real months, and its prediction depended on padding length: 0.304 padded vs 0.256 for the same customer unpadded. Fix: gather each row to left-alignment and use `pack_padded_sequence`. Test: `test_gru_prediction_ignores_padding_steps`.

4. **LayerNorm lost precision in float16.** With half-precision inputs scaled to a few hundred, computing the mean and variance in float16 gave outputs off by up to 3.9 from `F.layer_norm`, which accumulates in float32. This is the code path used with mixed precision on GPU. Fix: compute mean and variance in float32 and cast back. Test: `test_layernorm_is_stable_in_float16`.

5. **Metrics returned NaN instead of failing.** `roc_auc_score` warns and returns NaN on single-class labels, and the AmEx metric divided by zero, so a bad split would produce a NaN row in the table. Fix: `_check` validates shapes, binary labels with both classes, and finite predictions. Test: `test_metrics_reject_single_class_labels`.

6. **Training edge cases.** A train split smaller than `batch_size` gave zero batches under `drop_last` and crashed later with `IndexError: list index out of range`. A run that diverged after some good epochs was reported as NaN even though its best checkpoint was valid. Fix: a clear `ValueError` up front; `train()` returns `diverged_epoch` and `has_checkpoint`, and the report evaluates the best checkpoint and counts divergences. Tests: `test_training_on_split_smaller_than_batch_size_raises_clear_error`, `test_divergence_keeps_best_checkpoint_and_reports_it` (injects a NaN loss at epoch 2 with `monkeypatch`), `test_report_aggregates_seeds_and_counts_divergence`.

## Tests

```bash
python -m pytest -q tests      # 15 tests, about 2 s on CPU
ruff check src tests benchmarks
```

`tests/test_models.py` checks the from-scratch components against PyTorch references, that padded months can't change a transformer prediction, and the AmEx metric bounds. `tests/test_audit_regressions.py` covers the bugs above, with small parquet fixtures written to `tmp_path` in the real AmEx column layout.

## Limitations

- The AmEx run hasn't been done yet. Everything above about real data is pending.
- The mixed-precision GPU path is unit-tested only for LayerNorm and has not been run end-to-end here (no GPU in the dev environment).
- Attention weights show where the model looks, not why it decided. They are not a causal explanation.
- The attention analysis uses only customers with all 13 statements, so that positions are comparable.
- Missing categorical values share index 0 with padding. Inside real months they contribute a zero embedding, which acts as a "missing" signal only through absence.

## Layout

```
src/data.py              loading, synthetic generator, split, train-only normalization
src/models.py            from-scratch transformer, packed GRU
src/train.py             training loop, optimizers, schedule, gradient logging
src/baseline.py          XGBoost on aggregated features
src/metrics.py           AUC, AmEx metric, Brier, input validation
src/analysis.py          attention analysis, plots, report
src/run_all.py           runs the baseline and every ablation for each seed
benchmarks/              attention timing
tests/                   unit and regression tests
results/                 outputs (synthetic sanity check committed; AmEx pending)
```
