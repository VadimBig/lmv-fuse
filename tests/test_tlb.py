"""
Unit tests for Temporal Late Binding.

Run:  python tests/test_tlb.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math

import torch

from lmv_fuse import TemporalLateBinding, TLBConfig


def test_forward_shape():
    """TLB forward returns the right shape."""
    cfg = TLBConfig(d=32, buffer_size=4, init_tau_ms=50.0)
    mod = TemporalLateBinding(cfg)

    B, K, T_b, n, d = 2, 5, 4, 20, 32
    features = torch.randn(B, K, T_b, n, d)
    times = torch.stack([torch.arange(0, T_b * 10, 10).float() for _ in range(K)])
    times = times.unsqueeze(0).expand(B, -1, -1).contiguous()   # [B, K, T_b]
    q = torch.full((B,), T_b * 10, dtype=torch.float32)

    out = mod(features, times, q)
    assert out.shape == (B, K, n, d), f"shape: {out.shape}"
    print(f"  forward_shape: PASS  ({tuple(out.shape)})")


def test_weights_sum_to_one():
    """Temporal weights sum to 1 for each (b, k)."""
    cfg = TLBConfig(d=16, buffer_size=4, init_tau_ms=50.0)
    mod = TemporalLateBinding(cfg)

    B, K, T_b = 2, 3, 4
    times = torch.randn(B, K, T_b).abs()                    # positive
    q = times.max(dim=-1).values.max(dim=-1).values + 1.0   # [B], ensures q > all
    w = mod.temporal_weights(q, times)                      # [B, K, T_b]

    sums = w.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6), \
        f"weights should sum to 1, got {sums}"
    print("  weights_sum_to_one: PASS")


def test_small_tau_recovers_latest_frame():
    """
    As tau -> 0, TLB should approach 'use the most recent frame' behavior,
    i.e. the weight on the entry with smallest offset (most recent) ->  1.
    """
    cfg = TLBConfig(d=16, buffer_size=4, init_tau_ms=0.01)
    mod = TemporalLateBinding(cfg)

    B, K, T_b = 1, 1, 4
    times = torch.tensor([[[0.0, 10.0, 20.0, 30.0]]])     # [B, K, T_b]
    q = torch.tensor([30.0])                               # latest is t=30

    w = mod.temporal_weights(q, times)[0, 0]               # [T_b]
    latest_idx = 3                                         # smallest offset (0)
    assert w[latest_idx].item() > 0.99, \
        f"small tau should concentrate on latest, got w[{latest_idx}]={w[latest_idx]}"
    print(f"  small_tau_recovers_latest_frame: PASS  (w_latest={w[latest_idx]:.4f})")


def test_large_tau_approaches_uniform():
    """As tau -> inf, TLB should approach uniform averaging over the buffer."""
    cfg = TLBConfig(d=16, buffer_size=4, init_tau_ms=1e6)
    mod = TemporalLateBinding(cfg)

    B, K, T_b = 1, 1, 4
    times = torch.tensor([[[0.0, 10.0, 20.0, 30.0]]])
    q = torch.tensor([30.0])

    w = mod.temporal_weights(q, times)[0, 0]
    uniform = torch.full_like(w, 1.0 / T_b)
    diff = (w - uniform).abs().max().item()
    assert diff < 1e-3, f"large tau should approach uniform, diff={diff}"
    print(f"  large_tau_approaches_uniform: PASS  (max diff={diff:.2e})")


def test_gradient_flow_through_tau():
    """Gradient reaches log_tau parameter when tuning the kernel."""
    cfg = TLBConfig(d=16, buffer_size=4, init_tau_ms=50.0)
    mod = TemporalLateBinding(cfg)

    B, K, T_b, n, d = 1, 2, 4, 10, 16
    features = torch.randn(B, K, T_b, n, d, requires_grad=True)
    times = torch.stack([torch.arange(0, T_b * 10, 10).float() for _ in range(K)])
    times = times.unsqueeze(0).expand(B, -1, -1).contiguous()
    q = torch.tensor([T_b * 10.0])

    out = mod(features, times, q)
    loss = out.pow(2).mean()
    loss.backward()

    assert mod.log_tau.grad is not None, "no gradient on log_tau"
    assert features.grad is not None, "no gradient on features"
    print(f"  gradient_flow_through_tau: PASS  (log_tau grad norm="
          f"{mod.log_tau.grad.norm().item():.4e})")


def test_proposition_1_error_linear_in_offset():
    """
    Empirical verification of Proposition 1: under Lipschitz feature
    evolution, TLB error grows linearly in effective temporal offset.

    Setup: create a synthetic "ground truth" feature F(t) that varies
    linearly with time t, Lipschitz constant L_t=1. Fill the buffer with
    F at past times, and compare F(t_query) against the TLB estimate.
    The error should be bounded above by L_t * Delta_bar_tau where
    Delta_bar_tau is computed by mod.effective_offset.
    """
    cfg = TLBConfig(d=16, buffer_size=4, init_tau_ms=20.0)
    mod = TemporalLateBinding(cfg).eval()

    B, K, T_b, n, d = 1, 1, 4, 8, 16

    # Linear feature evolution: F(t) = t * v  where v is a unit vector.
    # Lipschitz constant: L_t = 1.
    torch.manual_seed(0)
    v = torch.randn(n, d)
    v = v / v.norm()
    L_t = 1.0

    # Sweep different temporal offset configurations
    print()
    print("  Proposition 1 empirical check  (L_t = 1.0):")
    print(f"    {'t_q':>8} {'Delta_bar':>12} {'||err||_F':>12} {'bound':>12}  {'tight?':>8}")

    all_passed = True
    for t_q in [20.0, 40.0, 60.0, 100.0, 200.0]:
        # Buffer at times t_q - {80, 60, 40, 20} ms (oldest to newest)
        offsets = torch.tensor([80.0, 60.0, 40.0, 20.0])
        buffer_t = (t_q - offsets).view(1, 1, T_b)
        # Feature at time t = buffer_t: F_i^{(k)} = buffer_t * v
        scalars = buffer_t.view(1, 1, T_b, 1, 1)          # [1, 1, T_b, 1, 1]
        buffer_F = scalars * v.view(1, 1, 1, n, d)
        q = torch.tensor([t_q])

        with torch.no_grad():
            F_estimated = mod(buffer_F, buffer_t, q)[0, 0]   # [n, d]
            F_true = t_q * v                                 # ground truth
            err = (F_true - F_estimated).norm().item()

            delta_bar = mod.effective_offset(q, buffer_t)[0, 0].item()
            bound = L_t * delta_bar * math.sqrt(n * d)  # Frobenius of scalar*v

        # Actual Frobenius of the ground-truth vs estimate when both are
        # scalar * v is |scalar_diff| * ||v|| = |scalar_diff|
        scalar_err = abs(t_q - (buffer_t * mod.temporal_weights(q, buffer_t)
                                ).sum().item())
        tight = err <= scalar_err + 1e-5 and scalar_err <= delta_bar + 1e-5
        tight_str = "yes" if tight else "NO"
        if not tight:
            all_passed = False
        print(f"    {t_q:>8.1f} {delta_bar:>12.4f} {err:>12.4f} {delta_bar:>12.4f}  {tight_str:>8}")

    assert all_passed, "some configurations violated the bound"
    print("  proposition_1_bound: PASS")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all():
    tests = [
        test_forward_shape,
        test_weights_sum_to_one,
        test_small_tau_recovers_latest_frame,
        test_large_tau_approaches_uniform,
        test_gradient_flow_through_tau,
        test_proposition_1_error_linear_in_offset,
    ]
    print(f"Running {len(tests)} TLB unit tests...")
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
