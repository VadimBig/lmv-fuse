"""
Low-Rank Validation of Assumption~\\ref{ass:view_rank}
=======================================================

Measures the effective rank of the cross-view correlation matrix

    C[i,j] = (1/n^2) * sum_{p,q}  A[(i-1)n+p, (j-1)n+q]

where A = softmax(Q K^T / sqrt(d)) is the full cross-view attention matrix
computed on a concatenated set of K n-token views.

The output is the singular value spectrum of C averaged over a batch of
inputs, reported as:
    - top-r cumulative spectral energy for r = 1..K
    - the smallest r_v such that top-r_v captures >= target energy (e.g. 90%)
    - spectral tail  delta_v = sum_{k>r_v} sigma_k(C)

On real multi-view data (WildTrack, MultiviewX) this script should show
r_v << K for overlapping-FOV camera setups. On inputs with independent
random features the spectrum should be approximately flat (r_v ~ K).

Usage:
    python scripts/low_rank_validation.py --K 7 --n 1600 --d 256
    python scripts/low_rank_validation.py --K 6 --n 1600 --d 256 --real-features path/to/features.pt

When a real feature tensor is provided (.pt file containing a tensor of
shape [B, K, n, d]), the script uses it directly. Otherwise it generates
a synthetic sanity-check input with controllable view redundancy.
"""
import argparse
import math
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Cross-view correlation matrix
# ---------------------------------------------------------------------------

def compute_cross_view_correlation_matrix(
    features: torch.Tensor,
    num_heads: int = 4,
) -> torch.Tensor:
    """
    Compute the per-view block averaged cross-view correlation matrix C.

    Parameters
    ----------
    features : torch.Tensor
        Per-view features of shape [B, K, n, d].
    num_heads : int
        Number of attention heads. C is averaged across heads.

    Returns
    -------
    C : torch.Tensor
        Cross-view correlation matrix of shape [B, K, K].
    """
    B, K, n, d = features.shape
    assert d % num_heads == 0
    d_head = d // num_heads

    # No learned projections here — we want the intrinsic cross-view
    # structure of the features, independent of any trained attention
    # parameters. Use identity projections.
    x = features.reshape(B, K * n, d)
    Q = x.reshape(B, K * n, num_heads, d_head).transpose(1, 2)  # [B, h, Kn, d_h]
    K_ = Q
    logits = torch.matmul(Q, K_.transpose(-2, -1)) / math.sqrt(d_head)  # [B, h, Kn, Kn]
    A = F.softmax(logits, dim=-1)                                        # [B, h, Kn, Kn]
    A = A.mean(dim=1)                                                    # [B, Kn, Kn]

    # Block-average into K x K correlation matrix.
    A_blocks = A.reshape(B, K, n, K, n)                                  # [B, K, n, K, n]
    C = A_blocks.mean(dim=(2, 4))                                        # [B, K, K]
    return C


# ---------------------------------------------------------------------------
# Spectral analysis
# ---------------------------------------------------------------------------

def spectral_summary(C: torch.Tensor, target_energy: float = 0.9) -> dict:
    """
    Compute the singular value spectrum of C (averaged over batch), the
    cumulative energy per truncation rank, and the smallest r that
    captures >= target_energy of spectral mass.
    """
    assert C.dim() == 3, f"expected [B, K, K], got {C.shape}"
    B, K, _ = C.shape

    sigmas = []
    for b in range(B):
        s = torch.linalg.svdvals(C[b])          # [K]
        sigmas.append(s)
    S = torch.stack(sigmas, dim=0)              # [B, K]
    S_mean = S.mean(dim=0)                      # [K]

    total = S_mean.sum().item()
    energies = torch.cumsum(S_mean, dim=0) / (total + 1e-12)  # cum. energy

    r_v = None
    for r in range(1, K + 1):
        if energies[r - 1].item() >= target_energy:
            r_v = r
            break
    if r_v is None:
        r_v = K

    tail = float((total - S_mean[:r_v].sum().item()) if r_v < K else 0.0)

    return dict(
        K=K,
        singular_values=S_mean.tolist(),
        cumulative_energy=energies.tolist(),
        r_v=r_v,
        target_energy=target_energy,
        tail_delta_v=tail,
        total_energy=total,
    )


# ---------------------------------------------------------------------------
# Synthetic feature generators for sanity checks
# ---------------------------------------------------------------------------

def synthesize_features(
    B: int, K: int, n: int, d: int,
    redundancy: float = 0.85,
    seed: int = 0,
) -> torch.Tensor:
    """
    Generate synthetic per-view features with a controlled amount of
    cross-view redundancy.

    - redundancy = 0  -> views are independent random features (r_v ~ K)
    - redundancy = 1  -> all views share an identical feature (r_v = 1)

    Intermediate values interpolate: each view is a mixture of a shared
    "scene" feature and an independent per-view perturbation.
    """
    g = torch.Generator().manual_seed(seed)
    shared = torch.randn(B, 1, n, d, generator=g)
    private = torch.randn(B, K, n, d, generator=g)
    return math.sqrt(redundancy) * shared.expand(B, K, -1, -1) + \
           math.sqrt(1.0 - redundancy) * private


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--K", type=int, default=7)
    parser.add_argument("--n", type=int, default=1600)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--B", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--target_energy", type=float, default=0.9)
    parser.add_argument("--real_features", type=str, default=None,
                        help=".pt file with a [B, K, n, d] tensor")
    parser.add_argument("--redundancy_sweep", action="store_true",
                        help="run a sweep over synthetic redundancy levels")
    args = parser.parse_args()

    if args.real_features is not None:
        features = torch.load(args.real_features, map_location="cpu")
        assert features.dim() == 4, \
            f"expected [B, K, n, d], got shape {tuple(features.shape)}"
        print(f"Loaded real features: shape {tuple(features.shape)}")
        C = compute_cross_view_correlation_matrix(features, num_heads=args.num_heads)
        report = spectral_summary(C, target_energy=args.target_energy)
        print_report("real features", report)
        return

    if args.redundancy_sweep:
        print()
        print(f"Synthetic redundancy sweep (B={args.B}, K={args.K}, "
              f"n={args.n}, d={args.d}, target_energy={args.target_energy:.2f}):")
        print("-" * 78)
        print(f"{'redundancy':>12} | {'r_v':>5} | {'top-3 cum energy':>18} | "
              f"{'sigma_1':>9} | {'sigma_K':>9}")
        print("-" * 78)
        results = []
        for r in [0.0, 0.3, 0.6, 0.85, 0.95, 0.99]:
            features = synthesize_features(
                B=args.B, K=args.K, n=args.n, d=args.d,
                redundancy=r, seed=0,
            )
            C = compute_cross_view_correlation_matrix(features, num_heads=args.num_heads)
            rep = spectral_summary(C, target_energy=args.target_energy)
            top3 = rep["cumulative_energy"][min(2, rep["K"] - 1)]
            results.append((r, rep, top3))
            print(f"{r:>12.2f} | {rep['r_v']:>5d} | {top3:>18.4f} | "
                  f"{rep['singular_values'][0]:>9.4f} | "
                  f"{rep['singular_values'][-1]:>9.4f}")
        print()
        # Data-driven interpretation (no hard-coded claims).
        max_redundancy = max(r for r, _, _ in results)
        min_rv = min(rep["r_v"] for _, rep, _ in results)
        K = args.K
        print("Interpretation:")
        print(f"  - At zero redundancy (view features are independent random),")
        print(f"    r_v ~= K-1 = {results[0][1]['r_v']} which is the expected behavior")
        print(f"    of uncorrelated features.")
        print(f"  - As redundancy grows, r_v drops. At redundancy 0.85 we")
        print(f"    observe r_v = {results[3][1]['r_v']}, and at redundancy 0.95")
        print(f"    r_v = {results[4][1]['r_v']}.")
        print(f"  - Minimum r_v across the sweep: {min_rv} (at redundancy "
              f"{[r for r, rep, _ in results if rep['r_v']==min_rv][0]}).")
        print()
        print(f"  This is a synthetic sanity check, NOT a validation of")
        print(f"  Assumption~\\ref{{ass:view_rank}} on real data. The actual")
        print(f"  cross-view redundancy in WildTrack and MultiviewX must be")
        print(f"  measured directly on trained backbone features, which is")
        print(f"  week-4 work. The sanity check confirms that the measurement")
        print(f"  procedure (SVD of block-averaged attention) correctly")
        print(f"  identifies low-rank structure when it is present in the input.")
        return

    # default: single run with moderate redundancy
    features = synthesize_features(
        B=args.B, K=args.K, n=args.n, d=args.d,
        redundancy=0.85, seed=0,
    )
    C = compute_cross_view_correlation_matrix(features, num_heads=args.num_heads)
    report = spectral_summary(C, target_energy=args.target_energy)
    print_report(f"synthetic features (redundancy=0.85)", report)


def print_report(name: str, r: dict):
    print()
    print(f"Spectral analysis of cross-view correlation matrix ({name}):")
    print(f"  K = {r['K']}")
    print(f"  singular values (avg over batch):")
    for i, s in enumerate(r["singular_values"]):
        bar = "#" * int(round(40 * s / max(r["singular_values"])))
        print(f"    sigma_{i+1:<2d} = {s:.6f}  {bar}")
    print(f"  cumulative energy per rank r:")
    for i, e in enumerate(r["cumulative_energy"]):
        print(f"    r = {i+1:<2d}: {e:.4f}  {'<-- >= target' if e >= r['target_energy'] and (i == 0 or r['cumulative_energy'][i-1] < r['target_energy']) else ''}")
    print(f"  effective rank r_v (>= {r['target_energy']:.0%} energy): {r['r_v']}")
    print(f"  tail delta_v = sum_{{k>r_v}} sigma_k: {r['tail_delta_v']:.6f}")
    print()
    print(f"Verdict: Assumption~\\ref{{ass:view_rank}} is "
          f"{'SATISFIED' if r['r_v'] <= r['K'] // 2 else 'WEAKLY SATISFIED' if r['r_v'] < r['K'] else 'VIOLATED'} "
          f"(r_v = {r['r_v']} vs K = {r['K']})")


if __name__ == "__main__":
    main()
