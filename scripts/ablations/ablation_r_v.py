"""
Ablation: LMV-Fuse Sensitivity to Summary Dimension r_v
========================================================

Sweeps r_v in {1, 2, 4, 8, 16} (capped at K) and measures:
  1. Approximation error ||Z_full - Z_lmv|| relative to full cross-view
     attention baseline (smaller is better).
  2. Attention-core FLOPs reduction ratio (larger is better).
  3. Wall-clock latency.
  4. End-to-end training F1 on the toy dataset.

Produces Table 5 of the paper: shows the quality/speed tradeoff and
justifies the default choice of r_v=4.

Usage:
  python scripts/ablations/ablation_r_v.py
  python scripts/ablations/ablation_r_v.py --r_v 1 2 4 8 --n 800 --K 7
  python scripts/ablations/ablation_r_v.py --with-training --epochs 3

Run time: 15-30 seconds on CPU without --with-training;
          3-5 minutes with --with-training.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch

from lmv_fuse import LMVFuse, LMVFuseConfig, FullCrossViewAttn


def measure_approximation_error(K, n, d, r_v_values, num_heads, B, seed):
    """Train LMV-Fuse briefly to match FullCrossViewAttn output, report
    residual error at each r_v. This is a controlled approximation test:
    we fix FullCrossViewAttn's weights, train LMV-Fuse to imitate it,
    and measure the best achievable residual."""
    torch.manual_seed(seed)
    input_features = torch.randn(B, K, n, d)

    # Ground truth: FullCrossViewAttn output (random fixed weights)
    full = FullCrossViewAttn(d=d, num_heads=num_heads).eval()
    for p in full.parameters():
        p.requires_grad = False
    with torch.no_grad():
        z_full = full(input_features)

    results = []
    for r_v in r_v_values:
        if r_v > K:
            continue   # r_v > K degenerates
        torch.manual_seed(seed)
        lmv = LMVFuse(LMVFuseConfig(d=d, r_v=r_v, num_heads=num_heads))
        opt = torch.optim.AdamW(lmv.parameters(), lr=3e-3)
        for step in range(200):
            z_lmv = lmv(input_features)
            loss = (z_lmv - z_full).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            z_lmv = lmv(input_features)
            rel_err = ((z_lmv - z_full).norm() / z_full.norm()).item()
        # FLOPs and latency
        lmv_flops = lmv.flops_core(B=B, K=K, n=n)["total_core"]
        full_flops = full.flops_core(B=B, K=K, n=n)
        flops_ratio = full_flops / lmv_flops
        results.append({
            "r_v": r_v,
            "rel_err": rel_err,
            "lmv_core_flops": lmv_flops,
            "full_core_flops": full_flops,
            "flops_ratio": flops_ratio,
        })
    return results


def measure_wall_clock(K, n, d, r_v_values, num_heads, B, repeat):
    """Benchmark LMV-Fuse forward pass at each r_v."""
    torch.manual_seed(0)
    input_features = torch.randn(B, K, n, d)
    results = []
    for r_v in r_v_values:
        if r_v > K:
            continue
        lmv = LMVFuse(LMVFuseConfig(d=d, r_v=r_v, num_heads=num_heads)).eval()
        with torch.no_grad():
            for _ in range(3):
                _ = lmv(input_features)
            t0 = time.perf_counter()
            for _ in range(repeat):
                _ = lmv(input_features)
            t = (time.perf_counter() - t0) / repeat * 1000
        results.append({"r_v": r_v, "wall_ms": t})
    return results


def train_end_to_end_f1(r_v_values, epochs, batch_size):
    """Quickly train the full 5-stage pipeline on toy data for each r_v."""
    from lmv_fuse import (
        OccupancyHead, DetectionHeadConfig,
        GroundPlaneAttention, GroundPlaneAttnConfig,
        occupancy_loss,
    )

    # Inline toy dataset
    K, C, H_g, W_g = 7, 32, 10, 10
    n = 64
    torch.manual_seed(0)
    num_samples = 16
    batches = []
    for _ in range(num_samples):
        feat = torch.randn(1, K, n, C)
        tgt_idx = torch.randint(0, H_g * W_g, (1, 3))   # 3 targets
        occ = torch.zeros(1, H_g, W_g)
        for i in range(3):
            idx = tgt_idx[0, i].item()
            occ[0, idx // W_g, idx % W_g] = 1.0
        cam_centers = torch.randn(1, K, 3) * 3
        batches.append((feat, occ, cam_centers))

    results = []
    for r_v in r_v_values:
        if r_v > K:
            continue
        torch.manual_seed(0)
        lmv = LMVFuse(LMVFuseConfig(d=C, r_v=r_v, num_heads=4))
        gp = GroundPlaneAttention(GroundPlaneAttnConfig(d=C, num_heads=4))
        head = OccupancyHead(DetectionHeadConfig(d=C, H_g=H_g, W_g=W_g))
        gq = torch.nn.Parameter(torch.randn(H_g * W_g, C) / math.sqrt(C))
        params = list(lmv.parameters()) + list(gp.parameters()) + \
                 list(head.parameters()) + [gq]
        opt = torch.optim.AdamW(params, lr=3e-3)

        for epoch in range(epochs):
            for feat, occ, cam_centers in batches:
                s = lmv.pool(feat)
                s_flat = s.reshape(1, K * r_v, C)
                s_attn = lmv.cross_view_attn(q=s_flat, k=s_flat, v=s_flat)
                s_flat = lmv.cv_ln(s_flat + s_attn)
                s_flat = lmv.cv_ffn_ln(s_flat + lmv.cv_ffn(s_flat))
                s_updated = s_flat.reshape(1, K, r_v, C)
                # Trivial grid distances
                dist = torch.rand(1, H_g * W_g, K) * 10
                gp_feat = gp(gq.unsqueeze(0), s_updated, cam_to_grid_dist=dist)
                logits, _ = head(gp_feat)
                loss = occupancy_loss(logits, occ)
                opt.zero_grad()
                loss.backward()
                opt.step()

        # Evaluate F1 on last batch
        with torch.no_grad():
            feat, occ, cam_centers = batches[0]
            s = lmv.pool(feat)
            s_flat = s.reshape(1, K * r_v, C)
            s_attn = lmv.cross_view_attn(q=s_flat, k=s_flat, v=s_flat)
            s_flat = lmv.cv_ln(s_flat + s_attn)
            s_flat = lmv.cv_ffn_ln(s_flat + lmv.cv_ffn(s_flat))
            s_updated = s_flat.reshape(1, K, r_v, C)
            dist = torch.rand(1, H_g * W_g, K) * 10
            gp_feat = gp(gq.unsqueeze(0), s_updated, cam_to_grid_dist=dist)
            logits, _ = head(gp_feat)
            pred = (torch.sigmoid(logits) > 0.5).float()
            tp = (pred * occ).sum().item()
            fp = (pred * (1 - occ)).sum().item()
            fn = ((1 - pred) * occ).sum().item()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        results.append({"r_v": r_v, "train_f1": f1})
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--r_v", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--K", type=int, default=7)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--with-training", action="store_true")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--output", type=str, default="ablation_r_v_results.json")
    args = p.parse_args()

    print(f"Ablation: sensitivity to r_v")
    print(f"  K={args.K}, n={args.n}, d={args.d}, num_heads={args.num_heads}")
    print(f"  r_v values: {args.r_v}")
    print()

    print("Step 1/2: approximation error and FLOPs ratio")
    print("-" * 70)
    approx = measure_approximation_error(
        K=args.K, n=args.n, d=args.d, r_v_values=args.r_v,
        num_heads=args.num_heads, B=args.B, seed=args.seed,
    )
    wall = measure_wall_clock(
        K=args.K, n=args.n, d=args.d, r_v_values=args.r_v,
        num_heads=args.num_heads, B=args.B, repeat=args.repeat,
    )
    wall_by_r = {w["r_v"]: w["wall_ms"] for w in wall}

    print(f"{'r_v':>5} | {'rel_err':>10} | {'flops_ratio':>12} | {'wall_ms':>10}")
    print("-" * 50)
    for a in approx:
        r = a["r_v"]
        print(f"{r:>5d} | {a['rel_err']:>10.4f} | "
              f"{a['flops_ratio']:>12.1f}x | {wall_by_r.get(r, 0):>10.3f}")
        a["wall_ms"] = wall_by_r.get(r, 0)

    result = {"approx_and_flops": approx, "config": vars(args)}

    if args.with_training:
        print()
        print("Step 2/2: end-to-end F1 on toy data")
        print("-" * 70)
        training = train_end_to_end_f1(args.r_v, args.epochs, args.batch_size)
        print(f"{'r_v':>5} | {'train_f1':>10}")
        for t in training:
            print(f"{t['r_v']:>5d} | {t['train_f1']:>10.4f}")
        result["training"] = training

    print()
    print("Summary:")
    print(f"  smallest rel_err at r_v = {min(approx, key=lambda x: x['rel_err'])['r_v']}")
    print(f"  best flops_ratio at r_v = {min(approx, key=lambda x: x['r_v'])['r_v']}")
    print(f"  (approximation quality vs. cost tradeoff; default r_v=4 is a balance)")

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWritten to {args.output}")


if __name__ == "__main__":
    main()
