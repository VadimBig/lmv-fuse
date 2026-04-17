"""
Complexity measurement: wall-clock latency of LMV-Fuse vs full cross-view
attention, sweeping the number of cameras K.

Corresponds to Table~\\ref{tab:complexity_scaling} (Section 5.5).

Usage:
    python scripts/complexity_sweep.py
    python scripts/complexity_sweep.py --n 1600 --d 128 --repeat 20

Outputs a plain-text table of (K, LMV-total FLOPs, LMV wall-time,
full-CV FLOPs, full-CV wall-time, speedup). Runs on CPU by default; pass
--cuda to use GPU if available.
"""
import argparse
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from lmv_fuse import LMVFuse, LMVFuseConfig, FullCrossViewAttn


def bench_once(module, input_tensor, warmup=3, repeat=10):
    """Return mean forward-pass time in milliseconds."""
    module.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = module(input_tensor)
        torch.cuda.synchronize() if input_tensor.is_cuda else None
        t0 = time.perf_counter()
        for _ in range(repeat):
            _ = module(input_tensor)
        torch.cuda.synchronize() if input_tensor.is_cuda else None
        t1 = time.perf_counter()
    return (t1 - t0) / repeat * 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=400,
                   help="spatial tokens per view (smaller = faster CPU runs)")
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--r_v", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--Ks", type=int, nargs="+", default=[2, 4, 6, 8])
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--no_full_attn", action="store_true",
                   help="skip full attention baseline (if memory-bound)")
    args = p.parse_args()

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    cfg = LMVFuseConfig(d=args.d, r_v=args.r_v, num_heads=args.num_heads)
    lmv = LMVFuse(cfg).to(device)
    full = FullCrossViewAttn(d=args.d, num_heads=args.num_heads).to(device) \
           if not args.no_full_attn else None

    print(f"Complexity sweep on {device} (n={args.n}, d={args.d}, "
          f"r_v={args.r_v}, B={args.B})")
    print("=" * 92)
    header = (f"{'K':>4} | {'LMV FLOPs':>13} | {'LMV ms':>9} | "
              f"{'Full FLOPs':>14} | {'Full ms':>10} | {'FLOPs ratio':>12} | {'wall ratio':>11}")
    print(header)
    print("-" * len(header))

    rows = []
    for K in args.Ks:
        F = torch.randn(args.B, K, args.n, args.d, device=device)
        lmv_flops = lmv.flops(args.B, K, args.n)["total"]
        lmv_ms = bench_once(lmv, F, warmup=args.warmup, repeat=args.repeat)

        if full is not None:
            full_flops = full.flops(args.B, K, args.n)
            try:
                full_ms = bench_once(full, F, warmup=args.warmup, repeat=args.repeat)
                flops_ratio = full_flops / lmv_flops
                wall_ratio = full_ms / lmv_ms
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                full_ms = float("nan")
                flops_ratio = full_flops / lmv_flops
                wall_ratio = float("nan")
        else:
            full_flops = 0
            full_ms = float("nan")
            flops_ratio = float("nan")
            wall_ratio = float("nan")

        print(f"{K:>4d} | {lmv_flops:>13.3e} | {lmv_ms:>9.3f} | "
              f"{full_flops:>14.3e} | {full_ms:>10.3f} | "
              f"{flops_ratio:>12.1f} | {wall_ratio:>11.2f}")
        rows.append(dict(
            K=K, lmv_flops=lmv_flops, lmv_ms=lmv_ms,
            full_flops=full_flops, full_ms=full_ms,
            flops_ratio=flops_ratio, wall_ratio=wall_ratio,
        ))

    print()
    print("Scaling analysis (growth from smallest K to largest K):")
    k_min, k_max = args.Ks[0], args.Ks[-1]
    r_min = rows[0]
    r_max = rows[-1]
    k_ratio = k_max / k_min
    lmv_growth = r_max["lmv_ms"] / r_min["lmv_ms"] if r_min["lmv_ms"] > 0 else float("nan")
    if full is not None and r_min["full_ms"] > 0 and not torch.isnan(torch.tensor(r_max["full_ms"])):
        full_growth = r_max["full_ms"] / r_min["full_ms"]
    else:
        full_growth = float("nan")
    print(f"  K change:              {k_min} -> {k_max}  ({k_ratio:.1f}x)")
    print(f"  LMV-Fuse wall-time:    {r_min['lmv_ms']:.2f} -> {r_max['lmv_ms']:.2f} ms  "
          f"({lmv_growth:.2f}x; ideal linear = {k_ratio:.2f}x)")
    print(f"  Full CV-Attn wall-time: {r_min['full_ms']:.2f} -> {r_max['full_ms']:.2f} ms  "
          f"({full_growth:.2f}x; ideal quadratic = {k_ratio**2:.2f}x)")


if __name__ == "__main__":
    main()
