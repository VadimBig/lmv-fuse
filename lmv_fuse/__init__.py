"""LMV-Fuse reference implementation package."""
from .detection_head import (
    DetectionHeadConfig,
    OccupancyHead,
    gaussian_target_heatmap,
    occupancy_loss,
)
from .gpu_utils import (
    autocast_context,
    checkpointed,
    count_vram_usage,
    make_grad_scaler,
    reset_vram_peak,
    scaled_dot_product_attention_wrapper,
    select_device,
)
from .ground_plane import (
    FullMultiCameraFusion,
    GroundPlaneAttention,
    GroundPlaneAttnConfig,
    camera_to_grid_distance,
)
from .module import FullCrossViewAttn, LMVFuse, LMVFuseConfig, MultiHeadAttn, ViewSummaryPool
from .tlb import TemporalLateBinding, TLBConfig

__version__ = "0.1.0"

__all__ = [
    # Core
    "LMVFuse", "LMVFuseConfig", "FullCrossViewAttn", "ViewSummaryPool",
    "MultiHeadAttn",
    # Temporal
    "TemporalLateBinding", "TLBConfig",
    # Ground-plane + SQB
    "GroundPlaneAttention", "GroundPlaneAttnConfig", "FullMultiCameraFusion",
    "camera_to_grid_distance",
    # Detection head
    "OccupancyHead", "DetectionHeadConfig", "occupancy_loss",
    "gaussian_target_heatmap",
    # GPU utilities
    "select_device", "count_vram_usage", "reset_vram_peak",
    "autocast_context", "make_grad_scaler",
    "scaled_dot_product_attention_wrapper", "checkpointed",
]
