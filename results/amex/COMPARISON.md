# Paired bootstrap vs baseline (2000 resamples of 4500 test customers, 1171 defaulters)

Baseline: transformer (pre-LN, learned PE, AdamW, warmup). Each resample draws the same customers for both models, and AUC is averaged over seeds before taking the difference.

| Run | Δ AUC | 95% CI | bootstrap p | z (Δ / SE) | SE of Δ (paired) | SE of AUC alone |
|---|---|---|---|---|---|---|
| XGBoost (aggregated) | +0.0039 * | [+0.0015, +0.0062] | <0.001 | 3.2 | 0.0012 | 0.0028 |
| post-LN | -0.0033 * | [-0.0045, -0.0021] | <0.001 | 5.2 | 0.0006 | 0.0030 |
| no LayerNorm | -0.0068 * | [-0.0088, -0.0049] | <0.001 | 6.7 | 0.0010 | 0.0031 |
| SGD+momentum | -0.0060 * | [-0.0077, -0.0043] | <0.001 | 6.7 | 0.0009 | 0.0031 |
| Adam | -0.0000 | [-0.0000, +0.0000] | 0.077 | 1.7 | 0.0000 | 0.0029 |
| no warmup, lr 3e-3 | +0.0010 | [-0.0002, +0.0022] | 0.109 | 1.6 | 0.0006 | 0.0028 |
| warmup, lr 3e-3 | +0.0007 | [-0.0004, +0.0018] | 0.187 | 1.3 | 0.0005 | 0.0029 |
| sinusoidal PE | +0.0011 | [-0.0004, +0.0027] | 0.174 | 1.4 | 0.0008 | 0.0029 |
| no PE | -0.0025 * | [-0.0041, -0.0012] | <0.001 | 3.4 | 0.0007 | 0.0030 |
| 1 head | +0.0007 | [-0.0003, +0.0017] | 0.202 | 1.3 | 0.0005 | 0.0029 |
| 8 heads | -0.0009 * | [-0.0017, -0.0000] | 0.041 | 2.0 | 0.0004 | 0.0030 |
| 1 layer | -0.0002 | [-0.0018, +0.0014] | 0.808 | 0.2 | 0.0008 | 0.0029 |
| 6 layers | -0.0010 | [-0.0025, +0.0003] | 0.150 | 1.5 | 0.0007 | 0.0030 |
| dropout 0.0 | -0.0018 * | [-0.0028, -0.0008] | <0.001 | 3.6 | 0.0005 | 0.0030 |
| dropout 0.3 | +0.0001 | [-0.0007, +0.0009] | 0.827 | 0.2 | 0.0004 | 0.0030 |
| PyTorch default init | -0.0002 | [-0.0017, +0.0012] | 0.715 | 0.3 | 0.0008 | 0.0030 |
| GRU | -0.0009 | [-0.0031, +0.0012] | 0.388 | 0.8 | 0.0011 | 0.0030 |

\* 95% CI excludes 0. No correction for running 17 comparisons (Bonferroni threshold: p < 0.0029). With 2000 resamples the bootstrap p cannot resolve values below 0.001; the z column gives a normal approximation for those.
