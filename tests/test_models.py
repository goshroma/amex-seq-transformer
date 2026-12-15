import math

import numpy as np
import torch

from src.data import MAX_LEN, make_synthetic
from src.metrics import amex_metric
from src.models import LayerNorm, MultiHeadAttention, SeqTransformer


def test_layernorm_matches_torch():
    x = torch.randn(4, 7, 16)
    ours = LayerNorm(16)(x)
    ref = torch.nn.functional.layer_norm(x, (16,))
    assert torch.allclose(ours, ref, atol=1e-5)


def test_attention_matches_torch_sdpa():
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4)
    x = torch.randn(2, 6, 32)
    mask = torch.tensor([[True] * 6, [False, False, True, True, True, True]])
    out, w = mha(x, mask)
    q = mha._heads(mha.q(x)); k = mha._heads(mha.k(x)); v = mha._heads(mha.v(x))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
    ref = mha.o(ref.transpose(1, 2).reshape(2, 6, 32))
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
    assert w[1, :, :, :2].abs().max() < 1e-6


def test_padding_does_not_change_prediction():
    torch.manual_seed(0)
    d = make_synthetic(n_customers=50, seed=1)
    model = SeqTransformer(d.x_num.shape[-1], d.cat_cardinalities, dropout=0.0).eval()
    xn, xc, m = torch.from_numpy(d.x_num), torch.from_numpy(d.x_cat), torch.from_numpy(d.mask)
    i = int(np.where(d.mask.sum(1) < MAX_LEN)[0][0])
    a = model(xn[i:i + 1], xc[i:i + 1], m[i:i + 1])
    xn2 = xn[i:i + 1].clone()
    xn2[~m[i:i + 1]] = 99.0
    b = model(xn2, xc[i:i + 1], m[i:i + 1])
    assert torch.allclose(a, b, atol=1e-5)


def test_output_shapes_and_attention():
    d = make_synthetic(n_customers=8, seed=2)
    model = SeqTransformer(d.x_num.shape[-1], d.cat_cardinalities, n_layers=2, n_heads=4)
    logits, attns = model(torch.from_numpy(d.x_num), torch.from_numpy(d.x_cat), torch.from_numpy(d.mask), return_attn=True)
    assert logits.shape == (8,)
    assert len(attns) == 2 and attns[0].shape == (8, 4, MAX_LEN + 1, MAX_LEN + 1)


def test_amex_metric_bounds():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.25).astype(float)
    assert math.isclose(amex_metric(y, y), 1.0, abs_tol=1e-9)
    assert abs(amex_metric(y, rng.random(2000))) < 0.15
