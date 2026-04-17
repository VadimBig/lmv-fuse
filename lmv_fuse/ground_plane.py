"""
Ground-Plane Attention with Spatial Query Binding (SQB)
========================================================

Fourth stage of the multi-camera fusion pipeline. This module closes the
architectural loop that the week-3 code review identified: SQB as
described in the paper requires an explicit ground-plane query step,
which LMV-Fuse's per-view broadcast does not provide. GroundPlaneAttention
is that step.

Pipeline (overall framework):

    Step 0  per-view LASA backbone             [B, K, n, d]
    Step 1  TemporalLateBinding                [B, K, n, d]
    Step 2  LMVFuse (pool -> cross -> bcast)   [B, K, n, d] (updated)
            (internally produces summary       [B, K, r_v, d])
    Step 3  GroundPlaneAttention with SQB      [B, n_g, d]
    Step 4  Detection head                     ground-plane occupancy

In Step 3, ground-plane queries (one per cell of the discretized ground
plane) attend to the cross-view-updated summary tokens from all K cameras,
with a Gaussian spatial bias that upweights cameras physically close to
the query location.

The bias is:

    b_i(g) = - ||c_i - g||^2 / (2 * sigma^2)

where c_i is the (precomputed) camera center and g is the query location.
sigma is a learned scale parameter.
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .module import MultiHeadAttn


@dataclass
class GroundPlaneAttnConfig:
    d: int = 256
    num_heads: int = 4
    dropout: float = 0.0
    init_sigma: float = 5.0       # initial Gaussian scale (meters)
    min_sigma: float = 0.1         # clamp lower bound


class GroundPlaneAttention(nn.Module):
    """
    Ground-plane cross-view aggregation with SQB bias.

    Input shapes
    ------------
    ground_queries : [B, n_g, d]
        Ground-plane query features, one per discretized cell.
        Typically initialized from a learned positional embedding over
        the grid, or from a lightweight projection of per-cell geometric
        features (xyz, normal).
    summary_tokens : [B, K, r_v, d]
        Output of the LMVFuse cross-view attention step. Contains
        cross-view-aware summaries for each camera.
    camera_to_grid_dist : [B, n_g, K]
        Precomputed Euclidean distance from each camera center to each
        ground-plane query location. Computed from calibration; constant
        during inference.

    Output shape
    ------------
    ground_features : [B, n_g, d]
    """
    def __init__(self, cfg: GroundPlaneAttnConfig):
        super().__init__()
        self.cfg = cfg
        self.attn = MultiHeadAttn(cfg.d, cfg.num_heads, cfg.dropout)
        self.ln = nn.LayerNorm(cfg.d)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d, cfg.d * 4),
            nn.GELU(),
            nn.Linear(cfg.d * 4, cfg.d),
        )
        self.ffn_ln = nn.LayerNorm(cfg.d)

        # SQB bandwidth: parameterize log(sigma) for positivity
        self.log_sigma = nn.Parameter(torch.tensor(
            math.log(cfg.init_sigma), dtype=torch.float32
        ))

    # -----------------------------------------------------------------
    @property
    def sigma(self) -> torch.Tensor:
        return torch.exp(self.log_sigma).clamp(min=self.cfg.min_sigma)

    # -----------------------------------------------------------------
    def compute_sqb_bias(self, cam_to_grid_dist: torch.Tensor) -> torch.Tensor:
        """
        Compute the Gaussian SQB bias and broadcast it to the
        attention-logits shape expected by the broadcast step.

        Parameters
        ----------
        cam_to_grid_dist : [B, n_g, K]
            Euclidean distance from each camera to each ground-plane cell.

        Returns
        -------
        bias : [B, n_g, K * r_v]
            Per-query bias over all summary tokens, ready to be added to
            attention logits of shape [B, h, n_g, K * r_v].
        """
        sigma = self.sigma
        # b_i(g) = -d^2 / (2 sigma^2)
        bias_per_cam = -(cam_to_grid_dist ** 2) / (2.0 * sigma ** 2)
        return bias_per_cam   # [B, n_g, K]

    # -----------------------------------------------------------------
    def forward(
        self,
        ground_queries: torch.Tensor,       # [B, n_g, d]
        summary_tokens: torch.Tensor,       # [B, K, r_v, d]
        cam_to_grid_dist: Optional[torch.Tensor] = None,  # [B, n_g, K]
    ) -> torch.Tensor:
        B, n_g, d = ground_queries.shape
        B2, K, r_v, d2 = summary_tokens.shape
        assert B == B2 and d == d2, \
            f"batch/channel mismatch: {ground_queries.shape} vs {summary_tokens.shape}"

        # Flatten K summary tokens to [B, K*r_v, d]
        kv = summary_tokens.reshape(B, K * r_v, d)

        # Compute SQB bias and broadcast over the r_v dimension
        if cam_to_grid_dist is not None:
            assert cam_to_grid_dist.shape == (B, n_g, K), \
                f"cam_to_grid_dist shape {cam_to_grid_dist.shape} != {(B, n_g, K)}"
            sqb = self.compute_sqb_bias(cam_to_grid_dist)    # [B, n_g, K]
            # Expand to K*r_v by repeating each camera's bias r_v times
            sqb = sqb.unsqueeze(-1).expand(-1, -1, -1, r_v)  # [B, n_g, K, r_v]
            sqb = sqb.reshape(B, n_g, K * r_v)                # [B, n_g, K*r_v]
        else:
            sqb = None

        # Cross-attention with SQB bias
        y = self.attn(q=ground_queries, k=kv, v=kv, attn_bias=sqb)
        g = self.ln(ground_queries + y)
        g = self.ffn_ln(g + self.ffn(g))
        return g


# ---------------------------------------------------------------------------
# Helper: compute camera-to-grid distance from calibration
# ---------------------------------------------------------------------------

def camera_to_grid_distance(
    camera_centers: torch.Tensor,    # [K, 3]
    ground_grid: torch.Tensor,        # [n_g, 3]
) -> torch.Tensor:
    """
    Compute Euclidean distance from each camera center to each
    ground-plane grid point.

    Returns
    -------
    distances : [n_g, K]
    """
    c = camera_centers.unsqueeze(0)        # [1, K, 3]
    g = ground_grid.unsqueeze(1)            # [n_g, 1, 3]
    return torch.linalg.vector_norm(c - g, dim=-1)   # [n_g, K]


# ---------------------------------------------------------------------------
# Convenience: full multi-camera fusion pipeline
# ---------------------------------------------------------------------------

class FullMultiCameraFusion(nn.Module):
    """
    End-to-end multi-camera fusion pipeline composing TLB, LMVFuse, and
    GroundPlaneAttention. Intended as the reference implementation that
    downstream experiments evaluate.

    The module expects the caller to provide per-camera buffered features
    (possibly with timestamps) and precomputed camera-to-grid distances.
    """
    def __init__(
        self,
        d: int = 256,
        r_v: int = 4,
        num_heads: int = 4,
        use_tlb: bool = True,
        use_sqb: bool = True,
    ):
        super().__init__()
        from .module import LMVFuse, LMVFuseConfig
        from .tlb import TemporalLateBinding, TLBConfig

        self.d = d
        self.r_v = r_v
        self.use_tlb = use_tlb
        self.use_sqb = use_sqb

        if use_tlb:
            self.tlb = TemporalLateBinding(TLBConfig(d=d, buffer_size=4))
        self.lmv = LMVFuse(LMVFuseConfig(d=d, r_v=r_v, num_heads=num_heads))

        # We need access to LMVFuse's summary tokens for ground-plane
        # attention. Since LMVFuse.forward currently returns only the
        # updated per-view features, we add a method that exposes the
        # summary tokens as well.
        self.gp_attn = GroundPlaneAttention(GroundPlaneAttnConfig(
            d=d, num_heads=num_heads,
        ))

    def forward(
        self,
        features: torch.Tensor,            # [B, K, n, d] (if TLB off) or
                                            # [B, K, T_b, n, d] (if TLB on)
        ground_queries: torch.Tensor,      # [B, n_g, d]
        cam_to_grid_dist: Optional[torch.Tensor] = None,
        buffer_times: Optional[torch.Tensor] = None,
        query_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Step 1: temporal late binding
        if self.use_tlb:
            assert buffer_times is not None and query_time is not None, \
                "TLB requires buffer_times and query_time"
            F = self.tlb(features, buffer_times, query_time)
        else:
            F = features   # [B, K, n, d]

        # Step 2: LMVFuse (we need the summary tokens, so we replicate
        # the forward pass here)
        B, K, n, d = F.shape
        r_v = self.r_v

        # Step 2a: summary pooling
        s = self.lmv.pool(F)                                    # [B, K, r_v, d]

        # Step 2b: cross-view attention
        s_flat = s.reshape(B, K * r_v, d)
        s_attn = self.lmv.cross_view_attn(q=s_flat, k=s_flat, v=s_flat)
        s_flat = self.lmv.cv_ln(s_flat + s_attn)
        s_flat = self.lmv.cv_ffn_ln(s_flat + self.lmv.cv_ffn(s_flat))
        s_updated = s_flat.reshape(B, K, r_v, d)                # [B, K, r_v, d]

        # Step 3: ground-plane attention with SQB
        sqb_dist = cam_to_grid_dist if self.use_sqb else None
        ground_features = self.gp_attn(
            ground_queries, s_updated, cam_to_grid_dist=sqb_dist,
        )
        return ground_features                                   # [B, n_g, d]
