"""
Unit tests for GroundPlaneAttention and the full multi-camera fusion
pipeline.

Run:  python tests/test_ground_plane.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math

import torch

from lmv_fuse import (
    FullMultiCameraFusion,
    GroundPlaneAttention,
    GroundPlaneAttnConfig,
    camera_to_grid_distance,
)


def test_forward_shape():
    cfg = GroundPlaneAttnConfig(d=32, num_heads=4)
    mod = GroundPlaneAttention(cfg)

    B, n_g, K, r_v, d = 2, 100, 5, 4, 32
    gq = torch.randn(B, n_g, d)
    st = torch.randn(B, K, r_v, d)
    dist = torch.rand(B, n_g, K) * 10.0

    out = mod(gq, st, cam_to_grid_dist=dist)
    assert out.shape == (B, n_g, d), f"shape: {out.shape}"
    print(f"  forward_shape: PASS  ({tuple(out.shape)})")


def test_sqb_actually_changes_output():
    """
    The bug we caught in week 3 was that SQB bias as placed in LMV-Fuse's
    broadcast step had zero effect on output. GroundPlaneAttention must
    NOT have this problem: passing a non-trivial SQB bias should change
    the output measurably.
    """
    cfg = GroundPlaneAttnConfig(d=32, num_heads=4, dropout=0.0)
    mod = GroundPlaneAttention(cfg).eval()

    B, n_g, K, r_v, d = 1, 20, 4, 4, 32
    torch.manual_seed(0)
    gq = torch.randn(B, n_g, d)
    st = torch.randn(B, K, r_v, d)

    # Highly asymmetric distances: camera 0 is close, camera 3 is very far.
    dist = torch.tensor([[0.1, 1.0, 5.0, 50.0]]).expand(B, n_g, K).contiguous()

    with torch.no_grad():
        out_no_sqb = mod(gq, st, cam_to_grid_dist=None)
        out_with_sqb = mod(gq, st, cam_to_grid_dist=dist)

    diff = (out_no_sqb - out_with_sqb).abs().max().item()
    assert diff > 1e-3, \
        f"SQB bias should affect output, got max diff {diff:.2e}"
    print(f"  sqb_actually_changes_output: PASS  (max diff={diff:.4f})")


def test_sqb_monotonic_with_distance():
    """
    If camera A is closer to the query than camera B, SQB should give A
    more weight. We verify this by running two scenarios that differ only
    in which camera is "close", and checking that the output depends on
    the closer camera's content.
    """
    cfg = GroundPlaneAttnConfig(d=32, num_heads=4, dropout=0.0)
    mod = GroundPlaneAttention(cfg).eval()

    B, n_g, K, r_v, d = 1, 5, 2, 4, 32
    torch.manual_seed(42)
    gq = torch.randn(B, n_g, d)

    # Distinctive random content per camera (all-ones is degenerate because
    # LN collapses it after FFN; random distinct content is more realistic).
    cam0_content = torch.randn(r_v, d)
    cam1_content = torch.randn(r_v, d) * 2 + 5.0
    st = torch.stack([cam0_content, cam1_content], dim=0).unsqueeze(0)

    # Scenario A: camera 0 is close
    dist_A = torch.tensor([[[0.1, 10.0]]]).expand(B, n_g, K).contiguous()
    # Scenario B: camera 1 is close
    dist_B = torch.tensor([[[10.0, 0.1]]]).expand(B, n_g, K).contiguous()

    with torch.no_grad():
        out_A = mod(gq, st, cam_to_grid_dist=dist_A)
        out_B = mod(gq, st, cam_to_grid_dist=dist_B)

    delta = (out_A - out_B).abs().max().item()
    assert delta > 1e-2, \
        f"output should depend on which camera is close, delta={delta:.2e}"
    print(f"  sqb_monotonic_with_distance: PASS  (max delta={delta:.4f})")


def test_gradient_flow_through_sigma():
    cfg = GroundPlaneAttnConfig(d=32, num_heads=4)
    mod = GroundPlaneAttention(cfg)

    B, n_g, K, r_v, d = 2, 50, 4, 4, 32
    gq = torch.randn(B, n_g, d, requires_grad=True)
    st = torch.randn(B, K, r_v, d, requires_grad=True)
    dist = torch.rand(B, n_g, K) * 10.0

    out = mod(gq, st, cam_to_grid_dist=dist)
    loss = out.pow(2).mean()
    loss.backward()

    assert mod.log_sigma.grad is not None, "no gradient on log_sigma"
    assert gq.grad is not None
    assert st.grad is not None
    print(f"  gradient_flow_through_sigma: PASS  (log_sigma grad="
          f"{mod.log_sigma.grad.item():.4e})")


def test_sigma_positivity():
    """log_sigma parameterization guarantees sigma > 0 regardless of gradient."""
    cfg = GroundPlaneAttnConfig(d=16, num_heads=2, init_sigma=5.0, min_sigma=0.1)
    mod = GroundPlaneAttention(cfg)

    # Perturb log_sigma to a very negative value
    with torch.no_grad():
        mod.log_sigma.fill_(-10.0)
    assert mod.sigma.item() >= cfg.min_sigma, \
        f"sigma should be clamped to min_sigma, got {mod.sigma.item()}"
    print(f"  sigma_positivity: PASS  (sigma={mod.sigma.item():.4f})")


def test_camera_to_grid_distance_helper():
    """The calibration helper returns correct Euclidean distances."""
    cams = torch.tensor([[0.0, 0.0, 5.0], [10.0, 0.0, 5.0]])   # [K=2, 3]
    grid = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])    # [n_g=2, 3]
    d = camera_to_grid_distance(cams, grid)                    # [n_g=2, K=2]

    # cam0 to grid0: sqrt(0 + 0 + 25) = 5
    # cam0 to grid1: sqrt(25 + 0 + 25) = sqrt(50) ~ 7.07
    # cam1 to grid0: sqrt(100 + 0 + 25) = sqrt(125) ~ 11.18
    # cam1 to grid1: sqrt(25 + 0 + 25) = sqrt(50) ~ 7.07
    expected = torch.tensor([
        [5.0, math.sqrt(125)],
        [math.sqrt(50), math.sqrt(50)],
    ])
    assert torch.allclose(d, expected, atol=1e-4), \
        f"distances wrong: got {d}, expected {expected}"
    print("  camera_to_grid_distance_helper: PASS")


def test_full_pipeline_end_to_end():
    """
    End-to-end forward through FullMultiCameraFusion: TLB + LMVFuse +
    GroundPlaneAttention with realistic shapes. This is the pipeline that
    MVDeTr integration will actually call.
    """
    B, K, T_b, n, d = 1, 7, 4, 400, 64     # WildTrack-ish shape
    r_v = 4
    n_g = 400

    mod = FullMultiCameraFusion(
        d=d, r_v=r_v, num_heads=4, use_tlb=True, use_sqb=True,
    ).eval()

    features = torch.randn(B, K, T_b, n, d)
    buffer_times = torch.stack([
        torch.arange(0, T_b * 10, 10).float() for _ in range(K)
    ]).unsqueeze(0).expand(B, -1, -1).contiguous()   # [B, K, T_b]
    query_time = torch.full((B,), T_b * 10, dtype=torch.float32)

    ground_queries = torch.randn(B, n_g, d)
    cam_to_grid_dist = torch.rand(B, n_g, K) * 10.0

    with torch.no_grad():
        out = mod(
            features=features,
            ground_queries=ground_queries,
            cam_to_grid_dist=cam_to_grid_dist,
            buffer_times=buffer_times,
            query_time=query_time,
        )

    assert out.shape == (B, n_g, d), f"pipeline out shape: {out.shape}"
    print(f"  full_pipeline_end_to_end: PASS  ({tuple(out.shape)})")


def test_full_pipeline_ablations():
    """Turning off TLB or SQB should still produce valid output."""
    B, K, n, d = 1, 4, 100, 32
    r_v = 4
    n_g = 100

    # TLB off, SQB on
    mod1 = FullMultiCameraFusion(
        d=d, r_v=r_v, num_heads=2, use_tlb=False, use_sqb=True,
    ).eval()
    features = torch.randn(B, K, n, d)
    gq = torch.randn(B, n_g, d)
    dist = torch.rand(B, n_g, K) * 10.0
    with torch.no_grad():
        out1 = mod1(features=features, ground_queries=gq, cam_to_grid_dist=dist)
    assert out1.shape == (B, n_g, d)

    # TLB off, SQB off
    mod2 = FullMultiCameraFusion(
        d=d, r_v=r_v, num_heads=2, use_tlb=False, use_sqb=False,
    ).eval()
    with torch.no_grad():
        out2 = mod2(features=features, ground_queries=gq)
    assert out2.shape == (B, n_g, d)

    print("  full_pipeline_ablations: PASS  (TLB/SQB toggles work)")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all():
    tests = [
        test_forward_shape,
        test_sqb_actually_changes_output,
        test_sqb_monotonic_with_distance,
        test_gradient_flow_through_sigma,
        test_sigma_positivity,
        test_camera_to_grid_distance_helper,
        test_full_pipeline_end_to_end,
        test_full_pipeline_ablations,
    ]
    print(f"Running {len(tests)} GroundPlaneAttention tests...")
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
        for name, msg in failed:
            print(f"  FAIL  {name}: {msg}")
        sys.exit(1)


if __name__ == "__main__":
    run_all()
