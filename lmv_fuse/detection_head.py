"""
Detection Head (Stage 5)
=========================

Ground-plane occupancy decoder. Takes the [B, n_g, d] feature map
produced by GroundPlaneAttention (stage 4) and produces per-cell
occupancy scores and optional class logits.

This is an MVDet-style decoder: a small convolutional stack operating
on the reshaped ground-plane feature map [B, d, H_g, W_g], producing a
single-channel occupancy heatmap that is compared against ground-truth
target locations via Gaussian-blurred supervision.

The module is intentionally lightweight because the heavy lifting has
already been done by stages 1-4. Typical parameter count: ~10K to 50K.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DetectionHeadConfig:
    d: int = 256
    H_g: int = 20
    W_g: int = 20
    num_classes: int = 0        # 0 = occupancy only, K = occupancy + class
    hidden_dim: int = 64
    dropout: float = 0.1


class OccupancyHead(nn.Module):
    """
    MVDet-style ground-plane occupancy decoder.

    Input
    -----
    ground_features : [B, n_g, d]
        Flat sequence of ground-plane features from stage 4, where
        n_g = H_g * W_g.

    Output
    ------
    occupancy_logits : [B, H_g, W_g]
        Per-cell pre-sigmoid occupancy score. Higher = target present.
    class_logits (optional) : [B, num_classes, H_g, W_g]
        Per-cell class logits if num_classes > 0.
    """
    def __init__(self, cfg: DetectionHeadConfig):
        super().__init__()
        self.cfg = cfg

        self.conv1 = nn.Conv2d(cfg.d, cfg.hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(cfg.hidden_dim)
        self.conv2 = nn.Conv2d(cfg.hidden_dim, cfg.hidden_dim,
                               kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(cfg.hidden_dim)
        self.dropout = nn.Dropout2d(cfg.dropout)

        self.occ_head = nn.Conv2d(cfg.hidden_dim, 1, kernel_size=1)
        if cfg.num_classes > 0:
            self.cls_head = nn.Conv2d(cfg.hidden_dim, cfg.num_classes,
                                       kernel_size=1)
        else:
            self.cls_head = None

    def forward(
        self,
        ground_features: torch.Tensor,        # [B, n_g, d]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, n_g, d = ground_features.shape
        H_g, W_g = self.cfg.H_g, self.cfg.W_g
        assert n_g == H_g * W_g, \
            f"n_g={n_g} does not match H_g*W_g={H_g*W_g}"

        # Reshape to [B, d, H_g, W_g]
        x = ground_features.permute(0, 2, 1).reshape(B, d, H_g, W_g)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x)))

        occ = self.occ_head(x).squeeze(1)            # [B, H_g, W_g]
        cls = self.cls_head(x) if self.cls_head is not None else None
        return occ, cls


def occupancy_loss(
    pred_logits: torch.Tensor,            # [B, H_g, W_g]
    target_heatmap: torch.Tensor,          # [B, H_g, W_g] in [0, 1]
    pos_weight: float = 10.0,
) -> torch.Tensor:
    """
    Gaussian-weighted BCE occupancy loss, matching MVDet/MVDeTr conventions.

    Target heatmap is expected to be a Gaussian-blurred indicator of
    ground-truth locations (peak 1.0 at each target cell, decaying with
    distance). pos_weight upweights positive cells to counteract the
    strong negative bias of sparse occupancy (most cells are empty).
    """
    return F.binary_cross_entropy_with_logits(
        pred_logits, target_heatmap,
        pos_weight=torch.tensor(pos_weight, device=pred_logits.device),
        reduction="mean",
    )


def gaussian_target_heatmap(
    target_positions: torch.Tensor,       # [B, num_targets, 2] in (H_g, W_g) coords
    H_g: int,
    W_g: int,
    sigma: float = 2.0,
) -> torch.Tensor:
    """
    Render Gaussian-blurred target heatmap.

    For each target at position (h, w), place a 2D Gaussian peak on the
    grid. The final heatmap is the per-cell maximum across all targets
    (not the sum, to keep peak values at 1.0).
    """
    B = target_positions.shape[0]
    device = target_positions.device
    yy, xx = torch.meshgrid(
        torch.arange(H_g, device=device, dtype=torch.float32),
        torch.arange(W_g, device=device, dtype=torch.float32),
        indexing="ij",
    )
    heatmap = torch.zeros(B, H_g, W_g, device=device)
    for b in range(B):
        targets = target_positions[b]          # [num_targets, 2]
        for t in range(targets.shape[0]):
            h, w = targets[t, 0], targets[t, 1]
            if h < 0 or w < 0:                 # sentinel for missing target
                continue
            g = torch.exp(-((yy - h) ** 2 + (xx - w) ** 2) / (2 * sigma ** 2))
            heatmap[b] = torch.maximum(heatmap[b], g)
    return heatmap
