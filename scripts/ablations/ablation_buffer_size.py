"""
Ablation: TLB Buffer Size Sensitivity
======================================

Sweeps buffer size T_b in {1, 2, 4, 8, 16} and measures:
  1. Temporal error vs ground truth under the async out-of-order scenario
  2. Wall-clock latency of TLB forward pass
  3. Error growth curve as Delta_max (max async offset) increases

Produces Table 6 of the paper: shows that increasing buffer size helps
up to ~4 entries and plateaus afterwards, justifying the default T_b=4.

Usage:
  python scripts/ablations/ablation_buffer_size.py
  python scripts/ablations/ablation_buffer_size.py --T_b 1 2 4 8 16 --tau_ms 1.0

Run time: ~30 seconds on CPU.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch

from lmv_fuse import TemporalLateBinding, TLBConfig


def synthesize_trajectory(K, n, d, t_end_ms, num_steps, L_t=1.0, seed=0):
    """Linear feature evolution: F_i(t) = F_base + t*V where ||V|| = L_t."""
    g = torch.Generator().manual_seed(seed)
    F_base = torch.randn(K, n, d, generator=g)
    V = torch.randn(K, n, d, generator=g)
    V_norms = V.reshape(K, -1).norm(dim=-1, keepdim=True).reshape(K, 1, 1)
    V = V / V_norms * L_t
    times = torch.linspace(0, t_end_ms, num_steps)
    features = torch.stack([F_base + t.item() * V for t in times], dim=0)
    return features, times


def sample_async_buffer(features, times, query_time, T_b, delta_max, seed):
    """Fill buffer with T_b random entries in [query-delta_max, query]."""
    g = torch.Generator().manual_seed(seed)
    T, K, n, d = features.shape
    buffer_feats = torch.empty(1, K, T_b, n, d)
    buffer_t = torch.empty(1, K, T_b)
    for k in range(K):
        ts = query_time - torch.rand(T_b, generator=g) * delta_max
        for i in range(T_b):
            t_clamped = max(times[0].item(), min(ts[i].item(), times[-1].item()))
            idx = int(round((t_clamped - times[0].item()) /
                            (times[-1].item() - times[0].item()) * (T - 1)))
            buffer_feats[0, k, i] = features[idx, k]
            buffer_t[0, k, i] = t_clamped
    return buffer_feats, buffer_t


def measure_error(T_b_values, tau_ms, K, n, d, L_t, deltas, num_seeds, query_t=1500.0):
    """For each (T_b, delta), measure TLB error averaged over seeds."""
    features, times = synthesize_trajectory(
        K=K, n=n, d=d, t_end_ms=3000.0, num_steps=301, L_t=L_t,
    )

    results = []
    for T_b in T_b_values:
        cfg = TLBConfig(d=d, buffer_size=T_b, init_tau_ms=tau_ms, min_tau_ms=0.01)
        mod = TemporalLateBinding(cfg).eval()

        for delta in deltas:
            errors = []
            for seed in range(num_seeds):
                buf, buf_t = sample_async_buffer(
                    features, times, query_t, T_b, delta, seed,
                )
                q = torch.tensor([query_t])
                with torch.no_grad():
                    F_tlb = mod(buf, buf_t, q)
                    # Ground truth at query_t
                    t_ratio = query_t / 3000.0 * 300
                    idx0 = int(t_ratio)
                    alpha = t_ratio - idx0
                    F_true = ((1 - alpha) * features[idx0] +
                              alpha * features[min(idx0 + 1, 300)]).unsqueeze(0)
                    err = (F_true - F_tlb).reshape(1, K, -1).norm(dim=-1).mean().item()
                errors.append(err)
            results.append({
                "T_b": T_b,
                "delta_max_ms": delta,
                "mean_err": sum(errors) / len(errors),
            })
    return results


def measure_latency(T_b_values, K, n, d, repeat=10):
    """TLB forward latency at each T_b."""
    lat = []
    for T_b in T_b_values:
        cfg = TLBConfig(d=d, buffer_size=T_b, init_tau_ms=20.0)
        mod = TemporalLateBinding(cfg).eval()
        buf = torch.randn(1, K, T_b, n, d)
        buf_t = torch.rand(1, K, T_b) * 100
        q = torch.tensor([200.0])
        with torch.no_grad():
            for _ in range(3):
                _ = mod(buf, buf_t, q)
            t0 = time.perf_counter()
            for _ in range(repeat):
                _ = mod(buf, buf_t, q)
            t = (time.perf_counter() - t0) / repeat * 1000
        lat.append({"T_b": T_b, "wall_ms": t})
    return lat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--T_b", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--K", type=int, default=7)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--L_t", type=float, default=1.0)
    p.add_argument("--tau_ms", type=float, default=1.0)
    p.add_argument("--deltas", type=float, nargs="+",
                   default=[0, 50, 100, 200, 300])
    p.add_argument("--num_seeds", type=int, default=5)
    p.add_argument("--output", type=str, default="ablation_buffer_size_results.json")
    args = p.parse_args()

    print(f"Ablation: TLB buffer size sensitivity")
    print(f"  K={args.K}, n={args.n}, d={args.d}, L_t={args.L_t}")
    print(f"  T_b values: {args.T_b}, tau={args.tau_ms} ms")
    print()

    print("Step 1/2: error under async misalignment")
    print("-" * 70)
    errors = measure_error(
        T_b_values=args.T_b, tau_ms=args.tau_ms,
        K=args.K, n=args.n, d=args.d, L_t=args.L_t,
        deltas=args.deltas, num_seeds=args.num_seeds,
    )

    # Pivot: rows=T_b, cols=delta
    print(f"{'T_b':>5}", end="")
    for d in args.deltas:
        print(f" | {'Δ=' + str(int(d)):>8}", end="")
    print()
    print("-" * (8 + 11 * len(args.deltas)))
    for T_b in args.T_b:
        print(f"{T_b:>5d}", end="")
        for d in args.deltas:
            row = [e for e in errors if e["T_b"] == T_b and e["delta_max_ms"] == d]
            val = row[0]["mean_err"] if row else float("nan")
            print(f" | {val:>8.3f}", end="")
        print()

    print()
    print("Step 2/2: wall-clock latency")
    print("-" * 70)
    lat = measure_latency(args.T_b, args.K, args.n, args.d)
    print(f"{'T_b':>5} | {'wall_ms':>10}")
    for l in lat:
        print(f"{l['T_b']:>5d} | {l['wall_ms']:>10.3f}")

    # Interpretation
    print()
    errs_at_max = {e["T_b"]: e["mean_err"] for e in errors
                   if e["delta_max_ms"] == args.deltas[-1]}
    best_T_b = min(errs_at_max, key=errs_at_max.get)
    print(f"Best buffer size at Δ={args.deltas[-1]} ms: T_b={best_T_b} "
          f"(err={errs_at_max[best_T_b]:.3f})")
    diffs = [(t, errs_at_max.get(t, 999) - errs_at_max[best_T_b])
             for t in args.T_b]
    plateau_T_b = [t for t, diff in diffs if diff < errs_at_max[best_T_b] * 0.1]
    if plateau_T_b:
        print(f"Error within 10% of best at T_b >= {min(plateau_T_b)}")

    result = {"errors": errors, "latency": lat, "config": vars(args)}
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
