"""
LMV-MVDeTr Wrapper
===================

Drop-in replacement for MVDeTr's ShadowTransformer cross-view aggregation.
Uses the full five-stage LMV-Fuse pipeline including Ground-Plane
Attention (SQB), which is the architecturally-correct placement for
the camera-proximity reweighting.

Two variants are provided:

1. `LMVCrossViewAggregator` — simple drop-in that preserves the MVDeTr
   [B, K*C, H_g, W_g] interface. Applies LMV-Fuse per-view and does
   NOT apply SQB (SQB needs ground-plane queries, which this variant
   does not expose).

2. `LMVGroundPlaneAggregator` — full pipeline replacement that takes
   per-view features [B, K, C, H, W] and ground-plane queries, applies
   LMV-Fuse + GroundPlaneAttention with SQB, and returns a ground-plane
   feature map [B, C, H_g, W_g]. This is the recommended integration.
"""
from typing import Optional

import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lmv_fuse import (
    LMVFuse, LMVFuseConfig,
    GroundPlaneAttention, GroundPlaneAttnConfig,
    camera_to_grid_distance,
)


# ---------------------------------------------------------------------------
# Variant 1: simple MVDeTr-shaped drop-in (no SQB)
# ---------------------------------------------------------------------------

class LMVCrossViewAggregator(nn.Module):
    """
    Shape-preserving drop-in replacement for MVDeTr's ShadowTransformer.
    Does NOT apply SQB. Use LMVGroundPlaneAggregator if SQB is desired.
    """
    def __init__(self, K: int, C: int, r_v: int = 4, num_heads: int = 4):
        super().__init__()
        self.K = K
        self.C = C
        self.lmv = LMVFuse(LMVFuseConfig(
            d=C, r_v=r_v, num_heads=num_heads, dropout=0.0,
        ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, K*C, H_g, W_g]
        returns : [B, K*C, H_g, W_g]
        """
        B, KC, H_g, W_g = x.shape
        assert KC == self.K * self.C, \
            f"channel count {KC} does not match K*C = {self.K}*{self.C}"

        x_views = x.reshape(B, self.K, self.C, H_g * W_g)
        x_views = x_views.permute(0, 1, 3, 2).contiguous()   # [B, K, n, d]

        y_views = self.lmv(x_views)                            # [B, K, n, d]

        y = y_views.permute(0, 1, 3, 2).contiguous()
        y = y.reshape(B, self.K * self.C, H_g, W_g)
        return y


# ---------------------------------------------------------------------------
# Variant 2: full pipeline with Ground-Plane Attention and SQB
# ---------------------------------------------------------------------------

class LMVGroundPlaneAggregator(nn.Module):
    """
    Full pipeline: per-view features + calibration + ground-plane
    queries -> ground-plane feature map with SQB.

    This variant exposes the ground-plane query interface that
    GroundPlaneAttention with SQB needs. The output is a single
    ground-plane feature map that feeds the occupancy head, replacing
    MVDeTr's entire shadow-transformer + decoder stack.

    Parameters
    ----------
    K : int              number of cameras
    C : int              per-view channel dimension
    H_g, W_g : int       ground-plane grid dimensions
    r_v : int            LMV-Fuse summary dimension (default 4)
    num_heads : int      multi-head attention heads (default 4)
    init_sigma : float   initial SQB bandwidth (meters) (default 5.0)
    """
    def __init__(
        self, K: int, C: int, H_g: int, W_g: int,
        r_v: int = 4, num_heads: int = 4, init_sigma: float = 5.0,
    ):
        super().__init__()
        self.K = K
        self.C = C
        self.H_g = H_g
        self.W_g = W_g
        self.r_v = r_v

        self.lmv = LMVFuse(LMVFuseConfig(
            d=C, r_v=r_v, num_heads=num_heads, dropout=0.0,
        ))
        self.gp_attn = GroundPlaneAttention(GroundPlaneAttnConfig(
            d=C, num_heads=num_heads, dropout=0.0, init_sigma=init_sigma,
        ))

        # Learnable ground-plane query embeddings, one per cell
        n_g = H_g * W_g
        self.ground_queries = nn.Parameter(
            torch.randn(n_g, C) * (1.0 / (C ** 0.5))
        )

    def forward(
        self,
        per_view_features: torch.Tensor,        # [B, K, n, C]
        cam_to_grid_dist: Optional[torch.Tensor] = None,   # [B, n_g, K]
    ) -> torch.Tensor:
        """
        Returns ground-plane feature map of shape [B, C, H_g, W_g].
        """
        B, K_views, n, C = per_view_features.shape
        assert K_views == self.K and C == self.C

        # LMV-Fuse (but we need summary tokens, so we run stages manually
        # to expose s_updated).
        s = self.lmv.pool(per_view_features)            # [B, K, r_v, C]
        s_flat = s.reshape(B, K_views * self.r_v, C)
        s_attn = self.lmv.cross_view_attn(q=s_flat, k=s_flat, v=s_flat)
        s_flat = self.lmv.cv_ln(s_flat + s_attn)
        s_flat = self.lmv.cv_ffn_ln(s_flat + self.lmv.cv_ffn(s_flat))
        s_updated = s_flat.reshape(B, K_views, self.r_v, C)

        # Ground-plane attention with SQB
        gq = self.ground_queries.unsqueeze(0).expand(B, -1, -1)  # [B, n_g, C]
        gp = self.gp_attn(gq, s_updated, cam_to_grid_dist=cam_to_grid_dist)
        # gp: [B, n_g, C]

        # Reshape to [B, C, H_g, W_g]
        out = gp.permute(0, 2, 1).reshape(B, C, self.H_g, self.W_g)
        return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)

    print("Variant 1: LMVCrossViewAggregator (shape-preserving drop-in)")
    K, C, H_g, W_g = 7, 128, 40, 40
    B = 2
    agg1 = LMVCrossViewAggregator(K=K, C=C, r_v=4, num_heads=4)
    x = torch.randn(B, K * C, H_g, W_g)
    y = agg1(x)
    assert y.shape == x.shape, f"shape mismatch: {y.shape} vs {x.shape}"
    print(f"  forward OK: {tuple(y.shape)}")

    print()
    print("Variant 2: LMVGroundPlaneAggregator (full pipeline with SQB)")
    B, K, C, H_g, W_g = 2, 7, 128, 20, 20
    n = 400
    n_g = H_g * W_g
    agg2 = LMVGroundPlaneAggregator(K=K, C=C, H_g=H_g, W_g=W_g, r_v=4, num_heads=4)
    features = torch.randn(B, K, n, C)

    # No SQB
    y_no_sqb = agg2(features, cam_to_grid_dist=None)
    assert y_no_sqb.shape == (B, C, H_g, W_g)
    print(f"  without SQB: {tuple(y_no_sqb.shape)}")

    # With SQB: asymmetric distances to force real effect
    dist = torch.rand(B, n_g, K) * 15.0
    y_with_sqb = agg2(features, cam_to_grid_dist=dist)
    assert y_with_sqb.shape == (B, C, H_g, W_g)
    diff = (y_no_sqb - y_with_sqb).abs().max().item()
    print(f"  with SQB:    {tuple(y_with_sqb.shape)}  (max diff vs no-SQB = {diff:.4f})")
    assert diff > 1e-3, f"SQB should measurably change output, got diff={diff}"
    print(f"  SQB measurable effect: PASS")
