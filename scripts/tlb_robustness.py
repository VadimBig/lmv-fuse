"""
TLB Temporal Robustness
=======================

Empirical measurement of the degradation curve for Temporal Late Binding
under controlled temporal misalignment. Corresponds to Table 4
(`tab:temporal_robustness`) of Section 5.4.

Setup
-----
Since we don't have access to WildTrack ground truth + per-view
features yet, we use a synthetic test: simulate a multi-camera scene
where each camera produces features that evolve over time according to
a linear-Lipschitz process (this models smoothly moving pedestrians or
slowly changing backgrounds). We then:

1. Fill per-camera ring buffers with features from past timestamps.
2. Inject controlled per-camera timestamp offsets Delta_i in
   {0, 50, 100, 200, 300} ms.
3. Compute the TLB-aligned features at a query time, and compare them
   against the ground-truth features at that query time.
4. Measure the Frobenius error and compare against the theoretical
   bound from Proposition 1.

The result is a real degradation curve that we can report in Table 4
as "synthetic temporal robustness, pending real WildTrack measurement".

Usage:
    python scripts/tlb_robustness.py
    python scripts/tlb_robustness.py --K 7 --n 400 --d 64 --L_t 0.5
"""
import argparse
import math
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from lmv_fuse import TemporalLateBinding, TLBConfig


# ---------------------------------------------------------------------------
# Synthetic feature process
# ---------------------------------------------------------------------------

def synthesize_feature_trajectory(
    K: int, n: int, d: int,
    t_start_ms: float,
    t_end_ms: float,
    num_timesteps: int,
    L_t: float = 1.0,
    seed: int = 0,
) -> tuple:
    """
    Generate a synthetic feature trajectory for K cameras over time.

    Each camera's feature map evolves according to:
        F_i(t) = F_i_base  +  (t - t_start) * V_i  +  small_noise

    where F_i_base and V_i are fixed per-camera tensors drawn from
    N(0, 1). The Lipschitz constant with respect to time is L_t (we
    scale V_i to have norm exactly L_t).

    Returns
    -------
    features : torch.Tensor of shape [num_timesteps, K, n, d]
    times_ms : torch.Tensor of shape [num_timesteps]
    """
    g = torch.Generator().manual_seed(seed)
    F_base = torch.randn(K, n, d, generator=g)
    V = torch.randn(K, n, d, generator=g)
    # Scale V so that each camera's velocity has unit Frobenius norm *
    # L_t. Then ||F_i(t1) - F_i(t2)||_F = L_t * |t1 - t2|.
    V_norms = V.reshape(K, -1).norm(dim=-1, keepdim=True).reshape(K, 1, 1)
    V = V / V_norms * L_t

    times_ms = torch.linspace(t_start_ms, t_end_ms, num_timesteps)
    features = torch.empty(num_timesteps, K, n, d)
    for t_idx, t in enumerate(times_ms):
        dt = (t - t_start_ms).item()
        features[t_idx] = F_base + dt * V
    return features, times_ms


# ---------------------------------------------------------------------------
# Buffer assembly with injected misalignment
# ---------------------------------------------------------------------------

def assemble_buffer_sync(
    features: torch.Tensor,      # [T, K, n, d]  full trajectory
    times_ms: torch.Tensor,       # [T]
    query_time_ms: float,
    buffer_size: int,
    delta_max_ms: float,
    seed: int = 0,
) -> tuple:
    """
    Synchronous-but-delayed scenario: most recent buffer entry is at
    (query - offset), older entries at (query - offset - 10*i). In this
    setup, the latest entry is ALWAYS the closest to query time, so
    no-TLB (use latest) is optimal and TLB averaging can only hurt.
    This is a useful sanity-check baseline.
    """
    g = torch.Generator().manual_seed(seed)
    T, K, n, d = features.shape
    T_b = buffer_size

    buffer_feats = torch.empty(1, K, T_b, n, d)
    buffer_t = torch.empty(1, K, T_b)

    for k in range(K):
        offset = torch.rand(1, generator=g).item() * delta_max_ms
        most_recent_t = query_time_ms - offset
        for i in range(T_b):
            t = most_recent_t - i * 10.0
            t_clamped = max(times_ms[0].item(), min(t, times_ms[-1].item()))
            idx = int(round(
                (t_clamped - times_ms[0].item()) /
                (times_ms[-1].item() - times_ms[0].item()) * (T - 1)
            ))
            buffer_feats[0, k, T_b - 1 - i] = features[idx, k]
            buffer_t[0, k, T_b - 1 - i] = t_clamped

    return buffer_feats, buffer_t


def assemble_buffer_async(
    features: torch.Tensor,      # [T, K, n, d]  full trajectory
    times_ms: torch.Tensor,       # [T]
    query_time_ms: float,
    buffer_size: int,
    delta_max_ms: float,
    seed: int = 0,
) -> tuple:
    """
    Asynchronous scenario: each camera's buffer entries are sampled at
    irregular past times within a window of delta_max ms before the
    query, WITHOUT the guarantee that the latest timestamp is the
    closest to the query. This models real out-of-order arrivals where
    a camera might transmit a stale frame just after a fresher frame
    has arrived from another camera.

    In this setup, the optimal entry to use is the one with the smallest
    offset, which TLB's softmax kernel can learn to select. The no-TLB
    baseline that uses the last-written entry (latest timestamp) can be
    beaten by the older-but-closer entry if the buffer is out of order.
    """
    g = torch.Generator().manual_seed(seed)
    T, K, n, d = features.shape
    T_b = buffer_size

    buffer_feats = torch.empty(1, K, T_b, n, d)
    buffer_t = torch.empty(1, K, T_b)

    for k in range(K):
        # Random timestamps in [query - delta_max, query]
        ts = query_time_ms - torch.rand(T_b, generator=g) * delta_max_ms
        for i in range(T_b):
            t = ts[i].item()
            t_clamped = max(times_ms[0].item(), min(t, times_ms[-1].item()))
            idx = int(round(
                (t_clamped - times_ms[0].item()) /
                (times_ms[-1].item() - times_ms[0].item()) * (T - 1)
            ))
            buffer_feats[0, k, i] = features[idx, k]
            buffer_t[0, k, i] = t_clamped

    return buffer_feats, buffer_t


# ---------------------------------------------------------------------------
# Ground-truth feature at query time
# ---------------------------------------------------------------------------

def ground_truth_at_query(
    features: torch.Tensor,
    times_ms: torch.Tensor,
    query_time_ms: float,
) -> torch.Tensor:
    """Return F(query_time) by linear interpolation from the trajectory."""
    T, K, n, d = features.shape
    # Find the two nearest time indices
    ratio = ((query_time_ms - times_ms[0].item()) /
             (times_ms[-1].item() - times_ms[0].item()) * (T - 1))
    idx0 = int(math.floor(ratio))
    idx1 = min(idx0 + 1, T - 1)
    alpha = ratio - idx0
    return (1 - alpha) * features[idx0] + alpha * features[idx1]


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_scenario(
    mod: TemporalLateBinding,
    features: torch.Tensor,
    times_ms: torch.Tensor,
    assemble_fn,
    deltas: list,
    num_seeds: int,
    buffer_size: int,
    L_t: float,
    K: int,
    query_time: float = 1500.0,
) -> list:
    """Run one scenario (sync or async) and return per-Delta stats."""
    results = []
    for delta in deltas:
        errors, no_tlb_errors, best_possible = [], [], []
        for seed in range(num_seeds):
            buffer_F, buffer_t = assemble_fn(
                features, times_ms,
                query_time_ms=query_time,
                buffer_size=buffer_size,
                delta_max_ms=delta,
                seed=seed,
            )
            q = torch.tensor([query_time])

            with torch.no_grad():
                F_tlb = mod(buffer_F, buffer_t, q)
                F_true = ground_truth_at_query(features, times_ms, query_time).unsqueeze(0)

                err = (F_true - F_tlb).reshape(1, K, -1).norm(dim=-1).mean().item()

                # no-TLB baseline: use the last-written entry (index -1)
                F_latest = buffer_F[:, :, -1]
                err_latest = (F_true - F_latest).reshape(1, K, -1).norm(dim=-1).mean().item()

                # oracle baseline: use the entry closest in time to query
                #                 (best possible single-entry choice)
                offsets = (q.view(1, 1, 1) - buffer_t).abs()   # [1, K, T_b]
                best_idx = offsets.argmin(dim=-1, keepdim=True)  # [1, K, 1]
                best_idx_exp = best_idx.unsqueeze(-1).unsqueeze(-1).expand(
                    -1, -1, -1, buffer_F.shape[-2], buffer_F.shape[-1])
                F_best = buffer_F.gather(dim=2, index=best_idx_exp).squeeze(2)
                err_best = (F_true - F_best).reshape(1, K, -1).norm(dim=-1).mean().item()

            errors.append(err)
            no_tlb_errors.append(err_latest)
            best_possible.append(err_best)

        results.append(dict(
            delta=delta,
            tlb=sum(errors) / len(errors),
            no_tlb=sum(no_tlb_errors) / len(no_tlb_errors),
            oracle=sum(best_possible) / len(best_possible),
        ))
    return results


def print_table(name: str, rows: list):
    print(f"\n  Scenario: {name}")
    print(f"  {'Delta_max (ms)':>15} | {'TLB':>10} | {'no-TLB':>10} | "
          f"{'oracle':>10} | {'TLB vs no-TLB':>14}")
    print("  " + "-" * 72)
    for r in rows:
        tlb_vs_notlb = r["tlb"] - r["no_tlb"]
        marker = "WIN" if tlb_vs_notlb < 0 else ("tie" if abs(tlb_vs_notlb) < 0.1 else "lose")
        print(f"  {r['delta']:>15.1f} | {r['tlb']:>10.4f} | {r['no_tlb']:>10.4f} | "
              f"{r['oracle']:>10.4f} | {tlb_vs_notlb:>+8.4f} {marker}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, default=7)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--L_t", type=float, default=1.0,
                   help="Lipschitz constant of feature evolution (per ms)")
    p.add_argument("--buffer_size", type=int, default=4)
    p.add_argument("--num_seeds", type=int, default=10)
    p.add_argument("--Deltas", type=float, nargs="+",
                   default=[0.0, 50.0, 100.0, 200.0, 300.0])
    p.add_argument("--taus", type=float, nargs="+",
                   default=[1.0, 20.0, 100.0])
    args = p.parse_args()

    print(f"TLB temporal robustness experiment")
    print(f"  K={args.K}, n={args.n}, d={args.d}, L_t={args.L_t} per ms")
    print(f"  buffer size={args.buffer_size}, seeds={args.num_seeds}")
    print(f"  Delta_max sweep: {args.Deltas} ms")
    print(f"  tau sweep: {args.taus} ms")

    features, times_ms = synthesize_feature_trajectory(
        K=args.K, n=args.n, d=args.d,
        t_start_ms=0.0, t_end_ms=3000.0,
        num_timesteps=301, L_t=args.L_t, seed=0,
    )

    for tau in args.taus:
        cfg = TLBConfig(d=args.d, buffer_size=args.buffer_size,
                        init_tau_ms=tau, min_tau_ms=0.01)
        mod = TemporalLateBinding(cfg).eval()

        print()
        print("=" * 80)
        print(f"TAU = {tau} ms")
        print("=" * 80)

        sync_rows = run_scenario(
            mod, features, times_ms, assemble_buffer_sync,
            args.Deltas, args.num_seeds, args.buffer_size,
            args.L_t, args.K,
        )
        print_table("sync (fresh entry always closest)", sync_rows)

        async_rows = run_scenario(
            mod, features, times_ms, assemble_buffer_async,
            args.Deltas, args.num_seeds, args.buffer_size,
            args.L_t, args.K,
        )
        print_table("async (out-of-order arrivals)", async_rows)

    print()
    print("Interpretation:")
    print("  - sync scenario: each camera's most recent buffer entry is")
    print("    exactly (query - offset). The optimal strategy is to use")
    print("    that entry alone (no-TLB). TLB averaging over older entries")
    print("    can only hurt.")
    print("  - async scenario: buffer entries arrive out of order, so the")
    print("    last-written entry is NOT always the closest. TLB with an")
    print("    appropriate tau should select the closest entry and beat")
    print("    the naive no-TLB baseline.")
    print("  - tau small: weights concentrate on the closest entry (good")
    print("    for async, equivalent to 'pick best' oracle).")
    print("  - tau large: weights spread over all entries (smooths noise")
    print("    but averages errors for clean linear evolution).")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
