import math

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        x32 = x.float()
        mu = x32.mean(-1, keepdim=True)
        var = x32.var(-1, keepdim=True, unbiased=False)
        out = self.gamma.float() * (x32 - mu) * torch.rsqrt(var + self.eps) + self.beta.float()
        return out.to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dk).transpose(1, 2)

    def forward(self, x, key_mask):
        B, T, D = x.shape
        q, k, v = self._heads(self.q(x)), self._heads(self.k(x)), self._heads(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
        scores = scores.masked_fill(~key_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        scores = scores - scores.amax(-1, keepdim=True)
        weights = scores.exp()
        weights = weights / weights.sum(-1, keepdim=True)
        out = (self.drop(weights) @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(out), weights


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, norm="pre"):
        super().__init__()
        self.norm = norm
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.n1 = LayerNorm(d_model) if norm != "none" else nn.Identity()
        self.n2 = LayerNorm(d_model) if norm != "none" else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask):
        if self.norm == "post":
            a, w = self.attn(x, key_mask)
            x = self.n1(x + self.drop(a))
            x = self.n2(x + self.drop(self.ff(x)))
        else:
            a, w = self.attn(self.n1(x), key_mask)
            x = x + self.drop(a)
            x = x + self.drop(self.ff(self.n2(x)))
        return x, w


class PositionalEncoding(nn.Module):
    def __init__(self, kind, max_len, d_model):
        super().__init__()
        self.kind = kind
        if kind == "learned":
            self.pe = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        elif kind == "sinusoidal":
            pos = torch.arange(max_len).float()[:, None]
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe)

    def forward(self, x):
        if self.kind == "none":
            return x
        return x + self.pe[: x.size(1)]


class InputEmbedding(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d_model):
        super().__init__()
        self.num = nn.Linear(n_num, d_model)
        self.cats = nn.ModuleList([nn.Embedding(c, d_model, padding_idx=0) for c in cat_cardinalities])

    def forward(self, x_num, x_cat):
        h = self.num(x_num)
        for j, emb in enumerate(self.cats):
            h = h + emb(x_cat[..., j])
        return h


class SeqTransformer(nn.Module):
    def __init__(self, n_num, cat_cardinalities, max_len=13, d_model=64, n_heads=4, n_layers=3,
                 d_ff=128, dropout=0.1, norm="pre", pos="learned", init="xavier"):
        super().__init__()
        self.embed = InputEmbedding(n_num, cat_cardinalities, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = PositionalEncoding(pos, max_len + 1, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout, norm) for _ in range(n_layers)])
        self.final_norm = LayerNorm(d_model) if norm == "pre" else nn.Identity()
        self.head = nn.Linear(d_model, 1)
        if init == "xavier":
            self._xavier()

    def _xavier(self):
        for name, p in self.named_parameters():
            if p.dim() == 2 and "pe" not in name:
                nn.init.xavier_uniform_(p)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
        with torch.no_grad():
            for emb in self.embed.cats:
                emb.weight[emb.padding_idx].zero_()

    def forward(self, x_num, x_cat, mask, return_attn=False):
        h = self.embed(x_num, x_cat)
        B = h.size(0)
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        key_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=mask.device), mask], 1)
        h = self.pos(h)
        attns = []
        for blk in self.blocks:
            h, w = blk(h, key_mask)
            attns.append(w)
        logits = self.head(self.final_norm(h[:, 0])).squeeze(-1)
        return (logits, attns) if return_attn else logits


class SeqGRU(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d_model=64, n_layers=2, dropout=0.1, **_):
        super().__init__()
        self.embed = InputEmbedding(n_num, cat_cardinalities, d_model)
        self.gru = nn.GRU(d_model, d_model, n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_num, x_cat, mask, return_attn=False):
        h = self.embed(x_num, x_cat)
        T = mask.size(1)
        lengths = mask.sum(1)
        src = (torch.arange(T, device=mask.device)[None, :] + (T - lengths)[:, None]) % T
        h = torch.gather(h, 1, src[..., None].expand(-1, -1, h.size(-1)))
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.gru(packed)
        logits = self.head(h_n[-1]).squeeze(-1)
        return (logits, []) if return_attn else logits


def build_model(cfg, n_num, cat_cardinalities):
    kw = {k: cfg[k] for k in ["d_model", "n_heads", "n_layers", "d_ff", "dropout", "norm", "pos", "init"] if k in cfg}
    if cfg.get("model", "transformer") == "gru":
        return SeqGRU(n_num, cat_cardinalities, **kw)
    return SeqTransformer(n_num, cat_cardinalities, **kw)
