"""
Ablation: Scaling to Extreme K
================================

Extends the main complexity sweep (Table 3) to larger K values:
  K in {4, 8, 16, 32, 64}

measures wall-clock latency, FLOPs, and GPU memory for LMV-Fuse and
compares to full cross-view attention (where feasible).

Confirms that LMV-Fuse remains tractable at K=32 or K=64, while full
cross-view attention runs out of memory or becomes prohibitively slow.

This is the "headline" scaling plot showing the asymptotic advantage.

Usage:
  python scripts/ablations/ablation_scaling.py
  python scripts/ablations/ablation_scaling.py --K 4 8 16 32 --n 400

Run time: 30-60 seconds on CPU (longer at K=32+).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch

from lmv_fuse import LMVFuse, LMVFuseConfig, FullCrossViewAttn


def run_once(K, n, d, r_v, num_heads, B, repeat, warmup, skip_full=False):
    """Benchmark LMV vs Full at one (K, n) config."""
    torch.manual_seed(0)
    input_tensor = torch.randn(B, K, n, d)

    lmv = LMVFuse(LMVFuseConfig(d=d, r_v=r_v, num_heads=num_heads)).eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = lmv(input_tensor)
        t0 = time.perf_counter()
        for _ in range(repeat):
            _ = lmv(input_tensor)
        lmv_ms = (time.perf_counter() - t0) / repeat * 1000

    lmv_flops = lmv.flops(B=B, K=K, n=n)["total"]

    full_ms = float("nan")
    full_flops = float("nan")
    if not skip_full:
        try:
            full = FullCrossViewAttn(d=d, num_heads=num_heads).eval()
            full_flops = full.flops(B=B, K=K, n=n)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = full(input_tensor)
                t0 = time.perf_counter()
                for _ in range(repeat):
                    _ = full(input_tensor)
                full_ms = (time.perf_counter() - t0) / repeat * 1000
        except (RuntimeError, MemoryError) as e:
            print(f"    [full CV attn OOM at K={K}, n={n}]")

    return {
        "K": K, "n": n, "d": d, "r_v": r_v,
        "lmv_flops": lmv_flops, "lmv_ms": lmv_ms,
        "full_flops": full_flops, "full_ms": full_ms,
        "flops_ratio": full_flops / lmv_flops if full_flops == full_flops else float("nan"),
        "wall_ratio": full_ms / lmv_ms if full_ms == full_ms else float("nan"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--n", type=int, default=200,
                   help="tokens per view (keep small to not OOM full-attn)")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--r_v", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--skip-full-beyond-K", type=int, default=16,
                   help="skip full cross-view baseline above this K (memory)")
    p.add_argument("--output", type=str, default="ablation_scaling_results.json")
    args = p.parse_args()

    print(f"Ablation: scaling to extreme K")
    print(f"  K values: {args.K}, n={args.n}, d={args.d}, r_v={args.r_v}")
    print()
    print(f"{'K':>4} | {'LMV ms':>8} | {'Full ms':>10} | "
          f"{'LMV GFLOPs':>12} | {'Full GFLOPs':>13} | {'ratio':>8}")
    print("-" * 72)

    results = []
    for K in args.K:
        skip_full = K > args.skip_full_beyond_K
        r = run_once(
            K=K, n=args.n, d=args.d, r_v=args.r_v,
            num_heads=args.num_heads, B=args.B,
            repeat=args.repeat, warmup=args.warmup,
            skip_full=skip_full,
        )
        full_ms_str = f"{r['full_ms']:>10.2f}" if r['full_ms'] == r['full_ms'] else f"{'—':>10}"
        full_fl_str = f"{r['full_flops']/1e9:>13.2f}" if r['full_flops'] == r['full_flops'] else f"{'—':>13}"
        ratio_str = f"{r['wall_ratio']:>7.1f}x" if r['wall_ratio'] == r['wall_ratio'] else f"{'—':>8}"
        print(f"{K:>4d} | {r['lmv_ms']:>8.2f} | {full_ms_str} | "
              f"{r['lmv_flops']/1e9:>12.2f} | {full_fl_str} | {ratio_str}")
        results.append(r)

    print()
    if len(results) >= 2:
        K_min = results[0]["K"]
        K_max = results[-1]["K"]
        K_ratio = K_max / K_min
        lmv_growth = results[-1]["lmv_ms"] / results[0]["lmv_ms"]
        print(f"Scaling (K: {K_min} -> {K_max}, ratio {K_ratio:.1f}x):")
        print(f"  LMV-Fuse wall-time grows {lmv_growth:.2f}x "
              f"(ideal linear = {K_ratio:.2f}x)")
        # Full only if both ends are measured
        both_full = results[0]["full_ms"] == results[0]["full_ms"] and \
                    results[-1]["full_ms"] == results[-1]["full_ms"]
        if both_full:
            full_growth = results[-1]["full_ms"] / results[0]["full_ms"]
            print(f"  Full CV-Attn wall-time grows {full_growth:.2f}x "
                  f"(ideal quadratic = {K_ratio**2:.2f}x)")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
