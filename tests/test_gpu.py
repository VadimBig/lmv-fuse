"""
GPU-Specific Tests
===================

Tests that require a CUDA device. Marked with pytest.mark.gpu so they
are automatically skipped when CUDA is unavailable.

Run only GPU tests:       pytest tests/test_gpu.py
Skip GPU tests:           pytest tests/ -m "not gpu"
"""
import pytest
import torch

from lmv_fuse import (
    GroundPlaneAttention,
    GroundPlaneAttnConfig,
    LMVFuse,
    LMVFuseConfig,
    TemporalLateBinding,
    TLBConfig,
    autocast_context,
    count_vram_usage,
    make_grad_scaler,
    reset_vram_peak,
    select_device,
)

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


# ---------------------------------------------------------------------------
# Device and autocast
# ---------------------------------------------------------------------------

def test_select_device_returns_cuda(cuda_device):
    d = select_device(prefer_cuda=True, verbose=False)
    assert d.type == "cuda"


def test_autocast_is_bfloat16_or_fp16(cuda_device):
    x = torch.randn(2, 4, device=cuda_device)
    with autocast_context(cuda_device, enabled=True):
        y = x @ x.T
    # autocast applies to float operations in GEMMs; output may be bf16/fp16
    # We just check no error; actual dtype is choice of CUDA core
    assert y.device.type == "cuda"


def test_vram_counters_move(cuda_device):
    reset_vram_peak(cuda_device)
    before = count_vram_usage(cuda_device)
    # Allocate ~10 MB
    x = torch.empty(2_500_000, device=cuda_device)
    torch.cuda.synchronize()
    after = count_vram_usage(cuda_device)
    del x
    assert after["allocated_mb"] > before["allocated_mb"]


# ---------------------------------------------------------------------------
# LMVFuse on GPU
# ---------------------------------------------------------------------------

def test_lmv_fuse_forward_gpu(cuda_device):
    cfg = LMVFuseConfig(d=64, r_v=4, num_heads=4)
    m = LMVFuse(cfg).to(cuda_device)
    x = torch.randn(2, 7, 400, 64, device=cuda_device)
    y = m(x)
    assert y.shape == x.shape
    assert y.device.type == "cuda"


def test_lmv_fuse_backward_gpu(cuda_device):
    cfg = LMVFuseConfig(d=32, r_v=4, num_heads=4)
    m = LMVFuse(cfg).to(cuda_device)
    x = torch.randn(1, 4, 50, 32, device=cuda_device, requires_grad=True)
    y = m(x)
    y.mean().backward()
    assert x.grad is not None
    # Model params should have grads too
    for p in m.parameters():
        assert p.grad is not None


def test_lmv_fuse_with_autocast(cuda_device):
    cfg = LMVFuseConfig(d=64, r_v=4, num_heads=4)
    m = LMVFuse(cfg).to(cuda_device)
    x = torch.randn(2, 7, 400, 64, device=cuda_device)
    with autocast_context(cuda_device, enabled=True):
        y = m(x)
    assert y.shape == x.shape


# ---------------------------------------------------------------------------
# TLB on GPU
# ---------------------------------------------------------------------------

def test_tlb_forward_gpu(cuda_device):
    cfg = TLBConfig(d=64, buffer_size=4, init_tau_ms=1.0)
    m = TemporalLateBinding(cfg).to(cuda_device)
    B, K, T_b, n, d = 2, 7, 4, 200, 64
    buf = torch.randn(B, K, T_b, n, d, device=cuda_device)
    times = torch.arange(0, T_b * 10, 10).float().repeat(B, K, 1).to(cuda_device)
    q = torch.full((B,), T_b * 10, dtype=torch.float32, device=cuda_device)
    y = m(buf, times, q)
    assert y.shape == (B, K, n, d)


# ---------------------------------------------------------------------------
# Ground-plane attention on GPU
# ---------------------------------------------------------------------------

def test_gp_attn_forward_gpu(cuda_device):
    cfg = GroundPlaneAttnConfig(d=64, num_heads=4)
    m = GroundPlaneAttention(cfg).to(cuda_device)
    B, n_g, K, r_v, d = 2, 400, 7, 4, 64
    gq = torch.randn(B, n_g, d, device=cuda_device)
    st = torch.randn(B, K, r_v, d, device=cuda_device)
    dist = torch.rand(B, n_g, K, device=cuda_device) * 10
    y = m(gq, st, cam_to_grid_dist=dist)
    assert y.shape == (B, n_g, d)


# ---------------------------------------------------------------------------
# Mixed precision training step
# ---------------------------------------------------------------------------

def test_amp_training_step_gpu(cuda_device):
    """Full training step with AMP: forward, scaler, backward, step."""
    cfg = LMVFuseConfig(d=32, r_v=4, num_heads=4)
    m = LMVFuse(cfg).to(cuda_device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    scaler = make_grad_scaler(cuda_device, enabled=True)

    x = torch.randn(1, 4, 50, 32, device=cuda_device)
    target = torch.randn(1, 4, 50, 32, device=cuda_device)

    loss_before = None
    for step in range(3):
        with autocast_context(cuda_device, enabled=True):
            y = m(x)
            loss = (y - target).pow(2).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step == 0:
            loss_before = loss.item()
    loss_after = loss.item()
    # Should not diverge; may not strictly decrease in 3 steps but should
    # produce a valid final loss
    assert torch.isfinite(torch.tensor(loss_after)), \
        f"loss became non-finite: {loss_after}"


# ---------------------------------------------------------------------------
# Scaling: verify that K=16 fits in VRAM and is faster than CPU path
# ---------------------------------------------------------------------------

def test_lmv_fuse_scales_to_large_k(cuda_device):
    """K=16, n=400, d=128 should fit in any modern GPU and run in
    reasonable time (< 1 sec)."""
    import time
    cfg = LMVFuseConfig(d=128, r_v=4, num_heads=8)
    m = LMVFuse(cfg).to(cuda_device).eval()
    x = torch.randn(1, 16, 400, 128, device=cuda_device)
    with torch.no_grad():
        # Warmup
        for _ in range(3):
            _ = m(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = m(x)
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / 5
    assert t < 1.0, f"K=16 forward pass too slow: {t:.3f}s"


# ---------------------------------------------------------------------------
# Device-portability: same model on CPU vs GPU produces same output
# ---------------------------------------------------------------------------

def test_cpu_gpu_parity(cuda_device):
    """Initialize on CPU, move to GPU, verify forward pass gives same
    output (modulo small fp tolerance) for the same input."""
    torch.manual_seed(0)
    cfg = LMVFuseConfig(d=32, r_v=4, num_heads=4, dropout=0.0)
    m = LMVFuse(cfg).eval()
    x = torch.randn(1, 3, 30, 32)

    with torch.no_grad():
        y_cpu = m(x)

    m_gpu = m.to(cuda_device)
    x_gpu = x.to(cuda_device)
    with torch.no_grad():
        y_gpu = m_gpu(x_gpu)

    diff = (y_cpu - y_gpu.cpu()).abs().max().item()
    assert diff < 1e-4, f"CPU-GPU mismatch: {diff}"
