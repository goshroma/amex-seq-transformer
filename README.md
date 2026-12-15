# Transformer from scratch for credit default prediction

I wrote a transformer encoder in plain PyTorch (no `nn.Transformer`, no `nn.MultiheadAttention`, no `nn.LayerNorm`) and used it to predict credit card default from each customer's last 13 monthly statements in the [AmEx Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction) data. I compared it against XGBoost and a GRU, and ran ablations to see which transformer design choices actually matter on this kind of data.

Background: I work in business banking (credit origination for business clients), so I wanted to see how far a sequence model gets on monthly statement data compared with the gradient-boosting approach that usually wins on tabular credit data.

## Results

30,000 customers sampled from the training set (21k train / 4.5k val / 4.5k test), 2 seeds per config, Kaggle T4 GPU. Full table: [results/amex/RESULTS.md](results/amex/RESULTS.md)

| Model / change | Test AUC | AmEx metric |
|---|---|---|
| XGBoost on aggregated features | **0.9563** | **0.773** |
| Transformer (Pre-LN, learned PE, AdamW, warmup) | 0.9524 | 0.761 |
| GRU | 0.9515 | 0.749 |
| Transformer, no LayerNorm | 0.9451 | 0.725 |
| Transformer, SGD + momentum | 0.9464 | 0.722 |
| Transformer, Post-LN | 0.9491 | 0.739 |
| Transformer, no positional encoding | 0.9499 | 0.747 |

What I took from it. All models are scored on the same 4,500 test customers, so I compared each one to the default transformer (row 2 of the table) with a paired bootstrap: 2,000 resamples, same customers for both models, AUC averaged over the 2 seeds. That includes XGBoost and the GRU, so their numbers are "vs the default transformer" too. Full output: [results/amex/COMPARISON.md](results/amex/COMPARISON.md)

- **XGBoost still wins:** +0.0039 AUC (95% CI [+0.0015, +0.0062]). The transformer gets close from the raw monthly sequence with no feature engineering, but on 21k training customers it doesn't beat aggregates.
- **LayerNorm mattered most.** No LayerNorm: -0.0068 [-0.0088, -0.0049]. Post-LN: -0.0033 [-0.0045, -0.0021].
- **SGD + momentum was worse than AdamW:** -0.0060 [-0.0077, -0.0043], and less stable across seeds.
- **Month order helps, a little:** removing positional encoding cost -0.0025 [-0.0041, -0.0012]. Learned vs sinusoidal made no measurable difference.
- **Some dropout helps:** dropout 0 cost -0.0018 [-0.0028, -0.0008]. Going from 0.1 to 0.3 changed nothing.
- **No measurable effect:** warmup, 1 head, depth (1/3/6 layers), init, and GRU vs transformer all have CIs that include 0. Nothing diverged even at 3x the learning rate without warmup, which I think is because the model is shallow and Pre-LN.
- 8 heads came out -0.0009 (p = 0.041), but with 17 comparisons (16 ablations including the GRU, plus XGBoost) I'd expect about one result like that by chance, so I'm not counting it. The six results above all clear the Bonferroni threshold of p < 0.003 (0.05 / 17). The closest is XGBoost: none of the 2,000 resamples crossed zero, and a normal approximation (Δ / SE = 3.2) gives p ≈ 0.001.
- Adam and AdamW are identical: weight decay 0.01 is too small to matter, so this pair didn't really test it.

Pairing matters a lot here: the bootstrap SE of a single model's AUC is about 0.003, but the SE of the paired difference is 0.0004 to 0.0012, because most of the test-set noise is shared between models.

### Which months does the model look at?

![attention by month](results/amex/attention_by_month.png)

Mean `[CLS]` attention on each statement month, split by actual outcome (full-length customers only). Layer 1 leans toward recent months for everyone. In layers 2 and 3, non-defaulters get close to uniform attention (about 0.07 per month), while for defaulters it moves onto the last three statements (0.15 on the latest month in layer 2). So when the model flags someone, it's mostly reading the most recent quarter, which matches what you'd expect from credit behaviour (recent balance build-up, missed payments).

Caveat: attention shows where the model looks, not why it decided, and in later layers `[CLS]` already carries part of the prediction. A proper check would be masking the last three months and measuring the score drop. I haven't done that yet.

## What's implemented

- `src/models.py`: multi-head attention with a padding mask, LayerNorm, Pre-LN / Post-LN / no-norm blocks, learned and sinusoidal positional encoding, `[CLS]` token, and a GRU baseline with packed sequences
- `src/train.py`: training loop with AdamW (no decay on biases/norms/embeddings), linear warmup + cosine decay, gradient clipping, early stopping on val AUC, mixed precision on GPU, per-layer gradient norm logging
- `src/data.py`: keeps each customer's last 13 statements, left-pads shorter histories so index 12 is always the latest month, and fits clipping/standardization on the train split only
- `src/baseline.py`: XGBoost on mean/std/min/max/last/trend per feature
- `src/metrics.py`: AUC, Brier, and the competition's AmEx metric
- `src/run_all.py`: runs the baseline and all 16 ablations for each seed, saves every test prediction, then writes the results table and plots
- `src/compare.py`: paired bootstrap of each config's AUC difference against the baseline on the same test customers (`COMPARISON.md`)

The attention and LayerNorm are tested against PyTorch's own implementations (`scaled_dot_product_attention`, `layer_norm`) to 1e-5.

## Running it

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 22 tests, ~20s on CPU

# quick check on synthetic data (no download needed)
python -m src.run_all --data synthetic --n_customers 6000 --epochs 12

# real data: needs train.parquet (raddar's integer-dtype parquet version)
# and train_labels.csv (from the competition) in the same folder
python -m src.run_all --data amex --data_dir data --n_customers 30000 \
    --epochs 15 --batch_size 512 --seeds 0 1 --out results/amex
```

On Kaggle I added both datasets as inputs and symlinked the two files into `/kaggle/working/data`. The 30k run took under 15 minutes on a T4.

Flags: `--only normalization positional` runs a subset of ablation groups, `--skip_xgb` skips the baseline, and `--seeds` repeats each config with a fixed data split. At the end it saves all test predictions and runs the paired comparison; `python -m src.compare results/amex` reruns just that step (needs only numpy and scipy, no GPU).

## Bugs I hit

These came up when I reviewed the first working version. Each one has a regression test in `tests/test_regressions.py`.

1. **Test data leaked into normalization.** I was standardizing features using all customers before splitting. I noticed by changing one test customer's value and seeing the training tensors change. Now the stats are fitted on the train split only.
2. **Xavier init overwrote the padding embedding.** Applying `xavier_uniform_` to every 2-D weight also hit the embedding tables, including row 0 (`padding_idx`). Missing categories map to 0 and that row gets no gradient, so they carried a fixed random vector forever. It also made the init ablation unfair. Fixed by re-zeroing padding rows after init.
3. **The GRU was reading the padding.** Because histories are left-padded, the GRU stepped through the zero padding first, and the same customer got 0.304 padded vs 0.256 unpadded. Fixed by re-aligning each row and packing the sequences.
4. **Hand-written LayerNorm was wrong in float16.** Off by up to 3.9 vs `F.layer_norm` on large half-precision inputs, which is the mixed-precision GPU path. Now the mean and variance are computed in float32.
5. **Metrics quietly returned NaN** on a single-class label set instead of raising an error. Added input checks.
6. A train split smaller than the batch size crashed with an unhelpful `IndexError`, and a run that diverged late was reported as NaN even though it had a good earlier checkpoint. Both fixed.

## Trade-offs

- **Hand-written attention instead of PyTorch's fused version.** I wanted direct access to the attention weights, and at this sequence length it costs nothing. Timed on CPU (forward + backward, median of 60 runs): within 6% of `scaled_dot_product_attention` at 14 tokens, but 6x slower at 128 tokens because it builds the full score matrix. Fine here, not something I'd use for long sequences. Script: `benchmarks/attention_bench.py`.
- **Left padding.** Index 12 is always the latest statement, so position embeddings mean "months before the latest", which fits the question. The cost is that the GRU needs re-alignment before packing.
- **Random customer split, not a time split.** The training data covers one period per customer, so there's no clean out-of-time test. Results are about generalizing to new customers from the same period.
- **Seeds vary training only.** The split is fixed across seeds. The paired bootstrap covers test-set sampling, not seed-to-seed variance, which with 2 seeds is only roughly estimated (the ± values in RESULTS.md).

## Limitations / next steps

- 30k of 459k customers. A full-data run would probably narrow the XGBoost gap, or show it doesn't.
- 2 seeds and one 4.5k-customer test sample. The paired bootstrap covers test-set sampling, but more seeds would tighten the seed-to-seed part.
- Masking test for the attention finding (see above).
- Try a larger weight decay so Adam vs AdamW actually tests something.
- Missing categorical values share index 0 with padding, so "missing" only comes through as a zero embedding.

There's also a synthetic run in `results/synthetic_sanity_check/` with a signal I planted in the last two months, which I used to check that the attention analysis finds a known pattern before trusting it on real data.
