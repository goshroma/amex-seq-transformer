import argparse
import platform
import time

import torch
import torch.nn.functional as F

from src.models import MultiHeadAttention


def sdpa_forward(mha, x, key_mask):
    q, k, v = mha._heads(mha.q(x)), mha._heads(mha.k(x)), mha._heads(mha.v(x))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
    return mha.o(out.transpose(1, 2).reshape(x.shape))


def ours_forward(mha, x, key_mask):
    return mha(x, key_mask)[0]


def bench(fn, mha, x, key_mask, iters, warmup=10):
    for _ in range(warmup):
        fn(mha, x, key_mask).sum().backward()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(mha, x, key_mask).sum().backward()
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2] * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__}, {device}, {platform.processor() or platform.machine()}, {args.threads} threads")
    print("| batch | seq | d_model | heads | ours fwd+bwd (ms) | torch SDPA fwd+bwd (ms) | ratio |")
    print("|---|---|---|---|---|---|---|")
    for B, T, D, H in [(256, 14, 64, 4), (512, 14, 64, 4), (512, 14, 128, 8), (512, 128, 64, 4)]:
        mha = MultiHeadAttention(D, H).to(device)
        x = torch.randn(B, T, D, device=device, requires_grad=True)
        key_mask = torch.rand(B, T, device=device) > 0.2
        key_mask[:, 0] = True
        ours = bench(ours_forward, mha, x, key_mask, args.iters)
        ref = bench(sdpa_forward, mha, x, key_mask, args.iters)
        print(f"| {B} | {T} | {D} | {H} | {ours:.2f} | {ref:.2f} | {ours / ref:.2f}x |")


if __name__ == "__main__":
    main()
