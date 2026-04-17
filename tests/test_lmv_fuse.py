"""
Unit tests for LMV-Fuse.

Run: python -m pytest tests/test_lmv_fuse.py -v
Or:  python tests/test_lmv_fuse.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from lmv_fuse import FullCrossViewAttn, LMVFuse, LMVFuseConfig


def test_forward_shape():
    """Forward pass produces output of the same shape as input."""
    cfg = LMVFuseConfig(d=64, r_v=4, num_heads=4)
    mod = LMVFuse(cfg)

    B, K, n, d = 2, 4, 100, 64
    F = torch.randn(B, K, n, d)
    out = mod(F)

    assert out.shape == F.shape, f"shape mismatch: {out.shape} vs {F.shape}"
    print(f"  forward_shape: PASS  ({tuple(out.shape)})")


def test_gradient_flow():
    """Gradients flow through all three stages of LMV-Fuse."""
    cfg = LMVFuseConfig(d=32, r_v=2, num_heads=2)
    mod = LMVFuse(cfg)

    B, K, n, d = 1, 3, 20, 32
    F = torch.randn(B, K, n, d, requires_grad=True)
    out = mod(F)
    loss = out.pow(2).mean()
    loss.backward()

    assert F.grad is not None and F.grad.norm() > 0, "no gradient on input"
    has_pool_grad = mod.pool.attn.q_proj.weight.grad is not None
    has_cv_grad = mod.cross_view_attn.q_proj.weight.grad is not None
    has_bc_grad = mod.broadcast_attn.q_proj.weight.grad is not None

    assert has_pool_grad, "no gradient on pool"
    assert has_cv_grad, "no gradient on cross_view_attn"
    assert has_bc_grad, "no gradient on broadcast_attn"
    print("  gradient_flow: PASS")


def test_sqb_bias_shapes():
    """SQB bias accepts both [B,K,n] and [B,K,n,r_v] shapes."""
    cfg = LMVFuseConfig(d=32, r_v=4, num_heads=2)
    mod = LMVFuse(cfg)

    B, K, n, d = 2, 5, 50, 32
    F = torch.randn(B, K, n, d)

    bias_3d = torch.randn(B, K, n)          # will be broadcast over r_v
    bias_4d = torch.randn(B, K, n, cfg.r_v)

    out_3d = mod(F, sqb_bias=bias_3d)
    out_4d = mod(F, sqb_bias=bias_4d)

    assert out_3d.shape == F.shape
    assert out_4d.shape == F.shape
    print("  sqb_bias_shapes: PASS")


def test_zero_bias_equivalence():
    """Zero SQB bias gives the same output as no bias at all."""
    cfg = LMVFuseConfig(d=32, r_v=4, num_heads=2, dropout=0.0)
    mod = LMVFuse(cfg).eval()

    B, K, n, d = 2, 4, 30, 32
    torch.manual_seed(0)
    F = torch.randn(B, K, n, d)

    with torch.no_grad():
        out_none = mod(F)
        out_zero = mod(F, sqb_bias=torch.zeros(B, K, n))

    diff = (out_none - out_zero).abs().max().item()
    assert diff < 1e-6, f"zero bias should equal no bias, diff={diff}"
    print(f"  zero_bias_equivalence: PASS  (diff={diff:.2e})")


def test_flops_analytical_vs_expected():
    """
    Analytical FLOPs from module.flops() should match the cost expression
    from the paper's Eq. (lmv_cost):
        O(nKr_v d + K^2 r_v^2 d)
    plus linear-projection and FFN overhead.
    """
    cfg = LMVFuseConfig(d=256, r_v=4, num_heads=4)
    mod = LMVFuse(cfg)

    B, K, n = 1, 8, 6400
    f = mod.flops(B=B, K=K, n=n)

    # The three dominant attention terms should match the paper's Eq.
    # (lmv_cost) to within a factor accounting for per-layer projection
    # overhead. Core matmul cost estimate:
    pool_core = 2 * B * K * cfg.r_v * n * cfg.d
    cv_core = 2 * B * (K * cfg.r_v) ** 2 * cfg.d
    broadcast_core = 2 * B * K * n * cfg.r_v * cfg.d

    print()
    print("  LMV-Fuse FLOPs breakdown (B=1, K=8, n=6400, d=256, r_v=4):")
    for k, v in f.items():
        print(f"    {k:20s}  {v:.3e}")
    print("  Core matmul estimates:")
    print(f"    pool(core)            {pool_core:.3e}")
    print(f"    cross_view_attn(core) {cv_core:.3e}")
    print(f"    broadcast(core)       {broadcast_core:.3e}")

    # Module's reported counts include linear projections, so should be at
    # least as large as the core matmul estimates.
    assert f["pool"] >= pool_core, f"pool: {f['pool']} vs core {pool_core}"
    assert f["cross_view_attn"] >= cv_core
    assert f["broadcast"] >= broadcast_core
    print("  flops_analytical: PASS")


def test_linear_k_scaling():
    """
    LMV-Fuse cost should grow linearly in K for fixed n.
    Full cross-view attention should grow quadratically in K.
    Measure the ratio K=8 vs K=2 using attention-core FLOPs.
    """
    cfg = LMVFuseConfig(d=256, r_v=4, num_heads=4)
    mod = LMVFuse(cfg)
    full = FullCrossViewAttn(d=256, num_heads=4)

    n = 1600
    # Attention-core comparison (the central theoretical claim)
    K2 = mod.flops_core(B=1, K=2, n=n)
    K8 = mod.flops_core(B=1, K=8, n=n)
    lmv_growth = K8["total_core"] / K2["total_core"]

    full_K2 = full.flops_core(B=1, K=2, n=n)
    full_K8 = full.flops_core(B=1, K=8, n=n)
    full_growth = full_K8 / full_K2

    print()
    print(f"  Attention-core FLOPs growth K=2 -> K=8 (n={n}):")
    print(f"    LMV-Fuse:     {lmv_growth:.2f}x  (ideal linear = 4.00x)")
    print(f"    Full CV-Attn: {full_growth:.2f}x  (ideal quadratic = 16.00x)")

    assert 3.5 < lmv_growth < 5.5, \
        f"LMV-Fuse should grow ~linearly, got {lmv_growth}"
    assert 15.0 < full_growth < 17.0, \
        f"Full attn should grow ~quadratically, got {full_growth}"
    print("  linear_k_scaling: PASS")


def test_lmv_vs_full_speedup():
    """
    At the paper's canonical operating point (n=6400, K=8, d=256, r_v=4),
    compare LMV-Fuse against full cross-view attention in two regimes:

    1. Attention core only (the theoretical claim in the paper's Eq.
       (lmv_cost)): expected ~6000x.
    2. Full transformer block (attn + projections + FFN): expected
       ~10-100x, dominated by per-token FFN which scales as O(nKd^2)
       in both modules.
    """
    cfg = LMVFuseConfig(d=256, r_v=4, num_heads=4)
    mod = LMVFuse(cfg)
    full = FullCrossViewAttn(d=256, num_heads=4)

    B, K, n = 1, 8, 6400

    # Attention core only
    lmv_core = mod.flops_core(B=B, K=K, n=n)["total_core"]
    full_core = full.flops_core(B=B, K=K, n=n)
    core_speedup = full_core / lmv_core

    # Full transformer block (includes projections and FFN)
    lmv_total = mod.flops(B=B, K=K, n=n)["total"]
    full_total = full.flops(B=B, K=K, n=n)
    total_speedup = full_total / lmv_total

    print()
    print(f"  Operating point (B={B}, K={K}, n={n}, d={cfg.d}, r_v={cfg.r_v}):")
    print("  Attention-core only (paper Eq. lmv_cost claim):")
    print(f"    Full CV-Attn core:  {full_core:.3e}")
    print(f"    LMV-Fuse core:      {lmv_core:.3e}")
    print(f"    Speedup:            {core_speedup:.0f}x")
    print("  Full transformer block (with projections + FFN):")
    print(f"    Full CV-Attn total: {full_total:.3e}")
    print(f"    LMV-Fuse total:     {lmv_total:.3e}")
    print(f"    Speedup:            {total_speedup:.1f}x")

    # Core speedup must exceed 1000x (paper claim is ~6400x)
    assert core_speedup > 1000, \
        f"core speedup should be >1000x, got {core_speedup:.0f}x"
    # Total-block speedup should be >10x (dominated by FFN in both)
    assert total_speedup > 10, \
        f"total-block speedup should be >10x, got {total_speedup:.1f}x"
    print("  lmv_vs_full_speedup: PASS")


def test_output_differs_without_cross_view():
    """
    If we bypass the cross-view attention step, per-view outputs should
    differ from the full LMV-Fuse output. Sanity check that Step 2
    actually contributes.
    """
    cfg = LMVFuseConfig(d=32, r_v=4, num_heads=2, dropout=0.0)
    mod = LMVFuse(cfg).eval()

    B, K, n, d = 1, 4, 20, 32
    torch.manual_seed(42)
    F = torch.randn(B, K, n, d)

    with torch.no_grad():
        # Normal forward
        out_full = mod(F)

        # Now zero out the cross-view contribution by saving and restoring
        # weights
        orig_q = mod.cross_view_attn.q_proj.weight.data.clone()
        mod.cross_view_attn.q_proj.weight.data.zero_()
        out_no_cv = mod(F)
        mod.cross_view_attn.q_proj.weight.data.copy_(orig_q)

    diff = (out_full - out_no_cv).abs().max().item()
    assert diff > 1e-5, f"cross-view step should affect output, diff={diff}"
    print(f"  cross_view_step_contributes: PASS  (diff={diff:.2e})")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all():
    tests = [
        test_forward_shape,
        test_gradient_flow,
        test_sqb_bias_shapes,
        test_zero_bias_equivalence,
        test_flops_analytical_vs_expected,
        test_linear_k_scaling,
        test_lmv_vs_full_speedup,
        test_output_differs_without_cross_view,
    ]
    print(f"Running {len(tests)} LMV-Fuse unit tests...")
    print("=" * 60)
    passed = 0
    failed = []
    for fn in tests:
        try:
            fn()
            passed += 1
        except AssertionError as e:
            failed.append((fn.__name__, str(e)))
            print(f"  {fn.__name__}: FAIL  -- {e}")
        except Exception as e:
            failed.append((fn.__name__, f"{type(e).__name__}: {e}"))
            print(f"  {fn.__name__}: ERROR  -- {type(e).__name__}: {e}")
    print("=" * 60)
    print(f"Passed: {passed}/{len(tests)}")
    if failed:
        print("Failed:")
        for name, msg in failed:
            print(f"  - {name}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    run_all()
