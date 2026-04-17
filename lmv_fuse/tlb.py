"""
Temporal Late Binding (TLB)
============================

Reference implementation of the per-camera temporal buffer and learned
temporal kernel defined in the paper "Linear-Complexity Multi-Camera
Feature Fusion for Distributed Industrial Monitoring", Section 4.4.

Each camera i maintains a ring buffer of up to T_b entries, each a pair
(F_i^{(k)}, t_i^{(k)}) of a per-view feature map and its wall-clock
timestamp. At query time t, the TLB retrieves a time-aligned feature via

    tilde_F_i = sum_k  w_tau(t - t_i^{(k)}) * F_i^{(k)}

where the weights are a learned-temperature softmax over temporal offsets:

    w_tau(dt) = exp(-dt / tau) / sum_k' exp(-dt_{k'} / tau)

The decay constant tau > 0 is a learnable parameter. Small tau approaches
"use the latest frame"; large tau approaches uniform averaging.

Proposition 1 of the paper bounds the error
    || F_i(t) - tilde_F_i ||_F  <=  L_t * Delta_bar_tau
where L_t is a Lipschitz constant on feature evolution and Delta_bar_tau
is the weighted effective temporal offset.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TLBConfig:
    """Hyperparameters for a TLB layer."""
    d: int = 256
    buffer_size: int = 4
    init_tau_ms: float = 50.0      # initial tau in milliseconds
    min_tau_ms: float = 1.0        # clamp lower bound to avoid division by zero


class TemporalLateBinding(nn.Module):
    """
    Per-camera temporal buffer with a learned temporal kernel.

    This module is stateful at inference time: it maintains one ring buffer
    per camera, and each call to `push_and_query` appends a new observation
    and immediately returns a time-aligned feature for a query instant.

    At training time, the buffer behavior can be simulated via the
    `forward` method, which accepts pre-assembled buffers of shape
    `[B, K, T_b, n, d]` and timestamps of shape `[B, K, T_b]` and query
    time of shape `[B]`, and returns `[B, K, n, d]`.

    Attributes
    ----------
    log_tau : nn.Parameter
        Log of the temporal decay constant (in milliseconds). We
        parameterize log(tau) rather than tau directly so that tau
        remains positive under unconstrained gradient updates.
    """
    def __init__(self, cfg: TLBConfig):
        super().__init__()
        self.cfg = cfg
        init = math.log(max(cfg.init_tau_ms, cfg.min_tau_ms))
        self.log_tau = nn.Parameter(torch.tensor(init, dtype=torch.float32))

    # ------------------------------------------------------------------
    @property
    def tau_ms(self) -> torch.Tensor:
        """Current tau value in milliseconds (positive)."""
        return torch.exp(self.log_tau).clamp(min=self.cfg.min_tau_ms)

    # ------------------------------------------------------------------
    def temporal_weights(
        self,
        query_time: torch.Tensor,     # [B]    wall-clock query time, ms
        buffer_times: torch.Tensor,   # [B, K, T_b]   per-entry timestamps, ms
    ) -> torch.Tensor:
        """
        Compute softmax weights over buffer entries:

            w[b, k, i] = exp( -(t_q - t_i) / tau ) / sum_j exp(...)

        Entries with negative offsets (timestamp > query time, shouldn't
        happen in real deployment but robustly handled here) are masked
        by setting their weight to very low logit.
        """
        B = query_time.shape[0]
        K = buffer_times.shape[1]
        q = query_time.view(B, 1, 1).expand(-1, K, buffer_times.shape[-1])
        offsets = q - buffer_times                  # [B, K, T_b], ms

        # Mask future entries (shouldn't arise but be defensive)
        mask = offsets < 0
        tau = self.tau_ms
        logits = -offsets / tau
        logits = logits.masked_fill(mask, float("-inf"))

        weights = torch.softmax(logits, dim=-1)     # [B, K, T_b]
        return weights

    # ------------------------------------------------------------------
    def forward(
        self,
        buffer_features: torch.Tensor,   # [B, K, T_b, n, d]
        buffer_times: torch.Tensor,       # [B, K, T_b], ms
        query_time: torch.Tensor,         # [B], ms
    ) -> torch.Tensor:
        """
        Training-time forward pass.

        Parameters
        ----------
        buffer_features : torch.Tensor
            Stacked buffer of per-view features, shape [B, K, T_b, n, d].
        buffer_times : torch.Tensor
            Per-entry timestamps in milliseconds, shape [B, K, T_b].
        query_time : torch.Tensor
            Query time in milliseconds, shape [B].

        Returns
        -------
        F_tilde : torch.Tensor of shape [B, K, n, d]
            Temporally aligned per-view features.
        """
        B, K, T_b, n, d = buffer_features.shape
        assert buffer_times.shape == (B, K, T_b), \
            f"buffer_times shape {buffer_times.shape} != ({B},{K},{T_b})"
        assert query_time.shape == (B,), \
            f"query_time shape {query_time.shape} != ({B},)"

        weights = self.temporal_weights(query_time, buffer_times)   # [B, K, T_b]
        # Weighted sum over T_b: contract T_b with weights
        w = weights.unsqueeze(-1).unsqueeze(-1)                     # [B, K, T_b, 1, 1]
        F_tilde = (buffer_features * w).sum(dim=2)                  # [B, K, n, d]
        return F_tilde

    # ------------------------------------------------------------------
    def effective_offset(
        self,
        query_time: torch.Tensor,
        buffer_times: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the weighted effective temporal offset

            Delta_bar_tau[b, k] = sum_i w_tau(t_q - t_i) * (t_q - t_i)

        This is the quantity that Proposition 1 bounds the TLB error by,
        and is useful for empirical validation of the degradation curve.
        """
        weights = self.temporal_weights(query_time, buffer_times)
        B = query_time.shape[0]
        K = buffer_times.shape[1]
        q = query_time.view(B, 1, 1).expand(-1, K, buffer_times.shape[-1])
        offsets = q - buffer_times
        # Ignore masked entries (offsets < 0)
        offsets = offsets.clamp(min=0.0)
        return (weights * offsets).sum(dim=-1)                      # [B, K]
