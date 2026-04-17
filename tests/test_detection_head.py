"""
Unit tests for OccupancyHead and occupancy_loss.

Run:  python tests/test_detection_head.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from lmv_fuse import (
    DetectionHeadConfig,
    FullMultiCameraFusion,
    OccupancyHead,
    gaussian_target_heatmap,
    occupancy_loss,
)


def test_occupancy_head_shape():
    cfg = DetectionHeadConfig(d=64, H_g=20, W_g=20)
    head = OccupancyHead(cfg)

    B, n_g, d = 2, 400, 64
    gf = torch.randn(B, n_g, d)
    occ, cls = head(gf)
    assert occ.shape == (B, 20, 20), f"occ shape: {occ.shape}"
    assert cls is None
    print(f"  occupancy_head_shape: PASS  (occ={tuple(occ.shape)})")


def test_classification_head_shape():
    cfg = DetectionHeadConfig(d=64, H_g=20, W_g=20, num_classes=5)
    head = OccupancyHead(cfg)

    B, n_g, d = 2, 400, 64
    gf = torch.randn(B, n_g, d)
    occ, cls = head(gf)
    assert occ.shape == (B, 20, 20)
    assert cls.shape == (B, 5, 20, 20), f"cls shape: {cls.shape}"
    print(f"  classification_head_shape: PASS  (cls={tuple(cls.shape)})")


def test_gaussian_target_heatmap():
    """Heatmap should peak at target positions."""
    # Two targets at (5, 5) and (15, 15) on a 20x20 grid
    pos = torch.tensor([[[5.0, 5.0], [15.0, 15.0]]])    # [B=1, 2, 2]
    hm = gaussian_target_heatmap(pos, H_g=20, W_g=20, sigma=1.0)

    assert hm.shape == (1, 20, 20), f"heatmap shape: {hm.shape}"
    # Peak should be 1.0 at (5, 5) and (15, 15)
    assert hm[0, 5, 5] > 0.99, f"peak 1 wrong: {hm[0, 5, 5]}"
    assert hm[0, 15, 15] > 0.99, f"peak 2 wrong: {hm[0, 15, 15]}"
    # Corners should be near zero
    assert hm[0, 0, 0] < 0.01, f"corner should be ~0, got {hm[0, 0, 0]}"
    print("  gaussian_target_heatmap: PASS")


def test_occupancy_loss_gradient():
    """Loss backprops and decreases after one optimizer step."""
    cfg = DetectionHeadConfig(d=32, H_g=10, W_g=10)
    head = OccupancyHead(cfg)

    B, n_g, d = 2, 100, 32
    gf = torch.randn(B, n_g, d, requires_grad=True)
    pos = torch.tensor([[[5.0, 5.0]], [[3.0, 7.0]]])
    target = gaussian_target_heatmap(pos, H_g=10, W_g=10, sigma=1.0)

    opt = torch.optim.SGD(head.parameters(), lr=0.1)

    opt.zero_grad()
    occ, _ = head(gf)
    loss_before = occupancy_loss(occ, target).item()
    occ, _ = head(gf)
    occupancy_loss(occ, target).backward()
    opt.step()

    with torch.no_grad():
        occ_after, _ = head(gf)
        loss_after = occupancy_loss(occ_after, target).item()

    assert loss_after < loss_before, \
        f"loss should decrease: before={loss_before:.4f} after={loss_after:.4f}"
    print(f"  occupancy_loss_gradient: PASS  ({loss_before:.4f} -> {loss_after:.4f})")


def test_full_5_stage_pipeline():
    """
    End-to-end: TLB -> LMVFuse -> GroundPlaneAttention -> OccupancyHead,
    producing an occupancy heatmap from raw per-camera buffered features.
    """
    torch.manual_seed(0)
    B, K, T_b, n, d = 1, 7, 4, 400, 32
    H_g, W_g = 20, 20
    n_g = H_g * W_g   # must equal n in this test

    fusion = FullMultiCameraFusion(
        d=d, r_v=4, num_heads=4, use_tlb=True, use_sqb=True,
    ).eval()
    head = OccupancyHead(DetectionHeadConfig(
        d=d, H_g=H_g, W_g=W_g,
    )).eval()

    features = torch.randn(B, K, T_b, n, d)
    buffer_times = torch.stack([
        torch.arange(0, T_b * 10, 10).float() for _ in range(K)
    ]).unsqueeze(0).expand(B, -1, -1).contiguous()
    query_time = torch.full((B,), T_b * 10, dtype=torch.float32)
    ground_queries = torch.randn(B, n_g, d)
    cam_to_grid_dist = torch.rand(B, n_g, K) * 10.0

    with torch.no_grad():
        gp_features = fusion(
            features=features,
            ground_queries=ground_queries,
            cam_to_grid_dist=cam_to_grid_dist,
            buffer_times=buffer_times,
            query_time=query_time,
        )
        occ_logits, _ = head(gp_features)

    assert occ_logits.shape == (B, H_g, W_g), \
        f"pipeline output shape: {occ_logits.shape}"
    occ_range = (occ_logits.min().item(), occ_logits.max().item())
    print(f"  full_5_stage_pipeline: PASS  (shape={tuple(occ_logits.shape)}, "
          f"logit range=[{occ_range[0]:.2f}, {occ_range[1]:.2f}])")


# ---------------------------------------------------------------------------

def run_all():
    tests = [
        test_occupancy_head_shape,
        test_classification_head_shape,
        test_gaussian_target_heatmap,
        test_occupancy_loss_gradient,
        test_full_5_stage_pipeline,
    ]
    print(f"Running {len(tests)} DetectionHead tests...")
    print("=" * 60)
    passed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  {fn.__name__}: {type(e).__name__}: {e}")
    print("=" * 60)
    print(f"Passed: {passed}/{len(tests)}")
    if passed != len(tests):
        sys.exit(1)


if __name__ == "__main__":
    run_all()
