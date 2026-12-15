# Results (synthetic, 6000 customers, device cpu)

| Group | Run | Test AUC | AmEx metric | Brier | Params | Epochs |
|---|---|---|---|---|---|---|
| model | XGBoost (aggregated) | 0.9104 | 0.6458 | 0.1214 |  |  |
| baseline | transformer (pre-LN, learned PE, AdamW, warmup) | 0.9052 | 0.6383 | 0.1247 | 104193 | 12 |
| normalization | post-LN | 0.8969 | 0.6278 | 0.1302 | 104065 | 12 |
| normalization | no LayerNorm | 0.9006 | 0.6426 | 0.1283 | 103297 | 12 |
| optimizer | SGD+momentum | 0.8745 | 0.5721 | 0.1451 | 104193 | 12 |
| optimizer | Adam | 0.9051 | 0.6383 | 0.1247 | 104193 | 12 |
| warmup | no warmup, lr 3e-3 | 0.9080 | 0.6301 | 0.1248 | 104193 | 8 |
| warmup | warmup, lr 3e-3 | 0.9095 | 0.6515 | 0.1259 | 104193 | 11 |
| positional | sinusoidal PE | 0.9121 | 0.6553 | 0.1200 | 103297 | 10 |
| positional | no PE | 0.8984 | 0.6182 | 0.1278 | 103297 | 12 |
| heads | 1 head | 0.9104 | 0.6458 | 0.1220 | 104193 | 12 |
| heads | 8 heads | 0.9052 | 0.6383 | 0.1242 | 104193 | 12 |
| depth | 1 layer | 0.9133 | 0.6454 | 0.1198 | 37249 | 12 |
| depth | 6 layers | 0.9024 | 0.6222 | 0.1293 | 204609 | 12 |
| dropout | dropout 0.0 | 0.9032 | 0.6386 | 0.1273 | 104193 | 11 |
| dropout | dropout 0.3 | 0.8984 | 0.6126 | 0.1305 | 104193 | 12 |
| init | PyTorch default init | 0.9063 | 0.6239 | 0.1251 | 104193 | 12 |
| model | GRU | 0.9159 | 0.6546 | 0.1190 | 52609 | 11 |
