"""
GPU Utilities
==============

Helpers for running LMV-Fuse on GPU efficiently:
- `select_device()`        — auto-detect device + log specs
- `autocast_context()`     — mixed-precision training context manager
- `count_vram_usage()`     — report GPU memory usage
- `scaled_dot_product_attention_wrapper()` — uses PyTorch 2.x SDPA
                              (flash attention) when available
- `gradient_checkpoint()`  — wrap a module with gradient checkpointing
                              to save memory during training

All helpers degrade gracefully on CPU (no-op context managers, CPU
fallback paths) so the same code runs on either device.
"""
import contextlib
import functools
from typing import Callable, Optional

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def select_device(prefer_cuda: bool = True, verbose: bool = True) -> torch.device:
    """
    Return the best available device. If `prefer_cuda=True` and CUDA is
    available, return the CUDA device; otherwise CPU. Prints device info
    if `verbose=True`.
    """
    if prefer_cuda and torch.cuda.is_available():
        dev = torch.device("cuda")
        if verbose:
            n_gpu = torch.cuda.device_count()
            current = torch.cuda.current_device()
            name = torch.cuda.get_device_name(current)
            vram_gb = torch.cuda.get_device_properties(current).total_memory / 1e9
            cc = torch.cuda.get_device_capability(current)
            print(f"[gpu_utils] CUDA available: {n_gpu} device(s)")
            print(f"[gpu_utils] Using device {current}: {name}")
            print(f"[gpu_utils]   total VRAM: {vram_gb:.1f} GB")
            print(f"[gpu_utils]   compute capability: {cc[0]}.{cc[1]}")
    else:
        dev = torch.device("cpu")
        if verbose:
            print("[gpu_utils] Using CPU (CUDA not available or not requested)")
    return dev


def count_vram_usage(device: Optional[torch.device] = None) -> dict:
    """
    Return current VRAM usage in MB. If device is None or CPU, returns zeros.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0}
    return {
        "allocated_mb":     torch.cuda.memory_allocated(device) / 1e6,
        "reserved_mb":      torch.cuda.memory_reserved(device) / 1e6,
        "max_allocated_mb": torch.cuda.max_memory_allocated(device) / 1e6,
    }


def reset_vram_peak(device: Optional[torch.device] = None):
    """Reset peak VRAM stat; useful for per-step memory profiling."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


# ---------------------------------------------------------------------------
# Mixed precision
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def autocast_context(device: torch.device, enabled: bool = True,
                     dtype: Optional[torch.dtype] = None):
    """
    Context manager for mixed-precision forward pass.

    Usage:
        with autocast_context(device, enabled=True):
            out = model(x)

    On CUDA, uses torch.cuda.amp.autocast with dtype=bfloat16 on Ampere+
    (cc >= 8.0) and float16 on older GPUs. On CPU, autocast is a no-op
    wrapper.
    """
    if not enabled or device.type != "cuda":
        yield
        return

    if dtype is None:
        # Prefer bfloat16 on Ampere+ (cc >= 8.0), better numerics than fp16
        cc = torch.cuda.get_device_capability(device)
        dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16

    with torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True):
        yield


def make_grad_scaler(device: torch.device, enabled: bool = True):
    """
    Return a GradScaler if using CUDA fp16 autocast, otherwise a no-op.
    For bfloat16, no scaler is needed (dynamic range is sufficient).
    """
    if device.type == "cuda" and enabled:
        # Use GradScaler only for fp16; bf16 doesn't need it
        cc = torch.cuda.get_device_capability(device)
        if cc[0] < 8:
            return torch.amp.GradScaler("cuda", enabled=True)
    return _NoOpScaler()


class _NoOpScaler:
    """No-op drop-in for GradScaler so training code is unchanged."""
    def scale(self, loss): return loss
    def step(self, opt): opt.step()
    def update(self): pass
    def unscale_(self, opt): pass
    def state_dict(self): return {}
    def load_state_dict(self, state): pass


# ---------------------------------------------------------------------------
# Scaled dot-product attention (PyTorch 2.x Flash path when available)
# ---------------------------------------------------------------------------

def scaled_dot_product_attention_wrapper(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Wrapper around PyTorch 2.x `scaled_dot_product_attention` that falls
    back to a naive implementation on older torch versions.

    Shapes (standard):
        q : [..., n_q, d]
        k : [..., n_k, d]
        v : [..., n_k, d]

    Returns [..., n_q, d].

    When called on GPU with torch >= 2.0, this routes through
    Flash-Attention / memory-efficient attention paths, giving 2-4x
    speedup and major VRAM savings for large n.
    """
    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )
    # Naive fallback
    import math
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if attn_mask is not None:
        scores = scores + attn_mask
    attn = torch.nn.functional.softmax(scores, dim=-1)
    if dropout_p > 0:
        attn = torch.nn.functional.dropout(attn, p=dropout_p)
    return torch.matmul(attn, v)


# ---------------------------------------------------------------------------
# Gradient checkpointing
# ---------------------------------------------------------------------------

def checkpointed(module: nn.Module) -> Callable:
    """
    Return a callable that runs `module` under gradient checkpointing.

    Usage:
        forward_checkpointed = checkpointed(my_layer)
        y = forward_checkpointed(x)

    Gradient checkpointing trades compute for memory: re-computes
    activations during backward instead of storing them. Typically gives
    ~2x memory savings at ~33% compute overhead.
    """
    @functools.wraps(module.forward)
    def wrapper(*args, **kwargs):
        return torch.utils.checkpoint.checkpoint(
            module, *args, use_reentrant=False, **kwargs,
        )
    return wrapper
