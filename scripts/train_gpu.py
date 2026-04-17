"""
GPU-Optimized End-to-End Training
===================================

GPU-specific training script with:
  - Mixed-precision (autocast + GradScaler on fp16, bf16 on Ampere+)
  - Gradient checkpointing to reduce VRAM
  - Multi-GPU via DistributedDataParallel (opt-in via torchrun)
  - Checkpoint save/resume with optimizer state
  - TensorBoard logging
  - VRAM peak tracking

Usage (single GPU):
    python scripts/train_gpu.py \
        --dataset wildtrack --data-root ./datasets/Wildtrack \
        --epochs 20 --batch-size 2 --lr 1e-4 \
        --channel-dim 128 --use-amp

Usage (multi-GPU, e.g. 2x A100):
    torchrun --standalone --nproc_per_node=2 \
        scripts/train_gpu.py \
        --dataset wildtrack --data-root ./datasets/Wildtrack \
        --epochs 20 --batch-size 2 --lr 2e-4 --use-amp

Usage (resume from checkpoint):
    python scripts/train_gpu.py --resume ./runs/last.pt

Falls back to CPU if no CUDA is available (same as train_end_to_end.py
but with all optimizations disabled). For plain CPU training, prefer
train_end_to_end.py.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lmv_fuse import (
    LMVFuse, LMVFuseConfig,
    GroundPlaneAttention, GroundPlaneAttnConfig,
    TemporalLateBinding, TLBConfig,
    OccupancyHead, DetectionHeadConfig,
    occupancy_loss,
    select_device, count_vram_usage, reset_vram_peak,
    autocast_context, make_grad_scaler,
    checkpointed,
)


# ---------------------------------------------------------------------------
# Lightweight image backbone (reused from CPU trainer)
# ---------------------------------------------------------------------------

class SimpleBackbone(nn.Module):
    def __init__(self, out_channels: int = 64, downsample: int = 16):
        super().__init__()
        self.out_channels = out_channels
        self.downsample = downsample
        cs = [32, 64, out_channels, out_channels]
        layers = []
        in_c = 3
        for c in cs:
            layers += [
                nn.Conv2d(in_c, c, 3, stride=2, padding=1),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
            ]
            in_c = c
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return self.net(x)


# ---------------------------------------------------------------------------
# Full pipeline model with GPU-optimized forward path
# ---------------------------------------------------------------------------

class LMVFuseDetectorGPU(nn.Module):
    def __init__(
        self, num_cameras, channel_dim=64, r_v=4, num_heads=4,
        H_g=30, W_g=90, use_tlb=False, use_sqb=True,
        floor_size_m=10.0, use_grad_checkpoint=False,
    ):
        super().__init__()
        self.K = num_cameras
        self.C = channel_dim
        self.r_v = r_v
        self.H_g, self.W_g = H_g, W_g
        self.use_tlb = use_tlb
        self.use_sqb = use_sqb
        self.floor_size_m = floor_size_m
        self.use_grad_checkpoint = use_grad_checkpoint

        self.backbone = SimpleBackbone(out_channels=channel_dim)

        if use_tlb:
            self.tlb = TemporalLateBinding(TLBConfig(
                d=channel_dim, buffer_size=4, init_tau_ms=1.0, min_tau_ms=0.01,
            ))

        self.lmv = LMVFuse(LMVFuseConfig(
            d=channel_dim, r_v=r_v, num_heads=num_heads, dropout=0.1,
        ))
        self.gp_attn = GroundPlaneAttention(GroundPlaneAttnConfig(
            d=channel_dim, num_heads=num_heads, dropout=0.1, init_sigma=5.0,
        ))
        self.ground_queries = nn.Parameter(
            torch.randn(H_g * W_g, channel_dim) / math.sqrt(channel_dim)
        )
        self.head = OccupancyHead(DetectionHeadConfig(
            d=channel_dim, H_g=H_g, W_g=W_g, hidden_dim=64, dropout=0.1,
        ))

    def forward(self, batch):
        images = batch["images"]
        B, K, _, H, W = images.shape

        # Stage 1: backbone (gradient checkpointed to save VRAM)
        flat = images.reshape(B * K, 3, H, W)
        if self.use_grad_checkpoint and self.training:
            feat_maps = torch.utils.checkpoint.checkpoint(
                self.backbone, flat, use_reentrant=False,
            )
        else:
            feat_maps = self.backbone(flat)
        _, C, Hp, Wp = feat_maps.shape
        n = Hp * Wp
        feats = feat_maps.reshape(B, K, C, n).permute(0, 1, 3, 2).contiguous()

        # Stage 2: TLB
        if self.use_tlb and "buffer_features" in batch and batch["buffer_features"] is not None:
            feats = self.tlb(
                batch["buffer_features"], batch["buffer_times"], batch["query_time"],
            )

        # Stage 3: LMV-Fuse
        s = self.lmv.pool(feats)
        s_flat = s.reshape(B, K * self.r_v, C)
        s_attn = self.lmv.cross_view_attn(q=s_flat, k=s_flat, v=s_flat)
        s_flat = self.lmv.cv_ln(s_flat + s_attn)
        s_flat = self.lmv.cv_ffn_ln(s_flat + self.lmv.cv_ffn(s_flat))
        s_updated = s_flat.reshape(B, K, self.r_v, C)

        # Stage 4: GP Attention with SQB
        if self.use_sqb and "camera_centers" in batch:
            dist = self._cam_to_grid_dist(batch["camera_centers"])
        else:
            dist = None
        gq = self.ground_queries.unsqueeze(0).expand(B, -1, -1)
        ground_feats = self.gp_attn(gq, s_updated, cam_to_grid_dist=dist)

        # Stage 5: Head
        occ_logits, _ = self.head(ground_feats)
        return {"occupancy_logits": occ_logits}

    def _cam_to_grid_dist(self, camera_centers):
        B = camera_centers.shape[0]
        device = camera_centers.device
        ys = torch.linspace(-self.floor_size_m / 2, self.floor_size_m / 2,
                            self.H_g, device=device)
        xs = torch.linspace(-self.floor_size_m / 2, self.floor_size_m / 2,
                            self.W_g, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([
            gx.flatten(), gy.flatten(),
            torch.zeros(self.H_g * self.W_g, device=device),
        ], dim=-1)
        c = camera_centers.unsqueeze(1)
        g = grid.unsqueeze(0).unsqueeze(2)
        return torch.linalg.vector_norm(c - g, dim=-1)


# ---------------------------------------------------------------------------
# DDP utilities
# ---------------------------------------------------------------------------

def is_distributed():
    return "LOCAL_RANK" in os.environ or "RANK" in os.environ


def setup_distributed():
    """Initialize torch.distributed if running under torchrun."""
    if is_distributed():
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def cleanup_distributed():
    if is_distributed():
        import torch.distributed as dist
        dist.destroy_process_group()


def is_main_process():
    return not is_distributed() or int(os.environ.get("RANK", "0")) == 0


# ---------------------------------------------------------------------------
# Dataset + collate (reuse from train_end_to_end)
# ---------------------------------------------------------------------------

def build_dataset(args):
    if args.dataset == "wildtrack":
        from wildtrack_loader import WildTrackDataset
        train = WildTrackDataset(
            root=args.data_root, mode="train",
            image_size=(270, 480), grid_reduce=4,
        )
        val = WildTrackDataset(
            root=args.data_root, mode="val",
            image_size=(270, 480), grid_reduce=4,
        )
        return train, val, 7, train.H_g, train.W_g, 36.0

    elif args.dataset == "synth":
        from synth_industrial_loader import SynthIndustrialDataset
        train = SynthIndustrialDataset(
            root=args.data_root, mode="train", image_size=(270, 480),
        )
        val = SynthIndustrialDataset(
            root=args.data_root, mode="val", image_size=(270, 480),
        )
        return train, val, train.K, 20, 20, 10.0

    elif args.dataset == "synthetic-toy":
        from train_end_to_end import _make_toy_dataset
        return _make_toy_dataset(), _make_toy_dataset(num_samples=4), \
            7, 10, 10, 10.0
    raise ValueError(f"Unknown dataset: {args.dataset}")


def collate(batch):
    out = {}
    for k in ("images", "camera_centers", "occupancy"):
        if k in batch[0]:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    if "frame_idx" in batch[0]:
        out["frame_idx"] = torch.tensor([b["frame_idx"] for b in batch])
    for k in ("intrinsics", "extrinsics_R", "extrinsics_t"):
        if k in batch[0]:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    if "target_xy_world" in batch[0]:
        out["target_xy_world"] = [b["target_xy_world"] for b in batch]
    return out


def batch_to_device(batch, device, non_blocking=True):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=non_blocking)
        elif isinstance(v, list):
            out[k] = [
                x.to(device, non_blocking=non_blocking)
                if isinstance(x, torch.Tensor) else x for x in v
            ]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Training loop with AMP
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    total_loss, total_tp, total_fp, total_fn, n = 0.0, 0, 0, 0, 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        with autocast_context(device, enabled=use_amp):
            out = model(batch)
            loss = occupancy_loss(out["occupancy_logits"], batch["occupancy"])
        total_loss += loss.item()
        n += 1

        pred = (torch.sigmoid(out["occupancy_logits"]) > 0.5).float()
        tgt = (batch["occupancy"] > 0.5).float()
        total_tp += (pred * tgt).sum().item()
        total_fp += (pred * (1 - tgt)).sum().item()
        total_fn += ((1 - pred) * tgt).sum().item()

    prec = total_tp / max(total_tp + total_fp, 1)
    rec = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "loss": total_loss / max(n, 1),
        "precision": prec, "recall": rec, "f1": f1,
    }


def save_checkpoint(path, epoch, model, optimizer, scaler, history):
    """Save resumable checkpoint. DDP-aware (saves underlying module)."""
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save({
        "epoch": epoch,
        "model": state,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if hasattr(scaler, "state_dict") else {},
        "history": history,
    }, path)


def load_checkpoint(path, model, optimizer=None, scaler=None, device=None):
    """Load checkpoint. Returns (start_epoch, history)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model"]
    if hasattr(model, "module"):
        model.module.load_state_dict(state)
    else:
        model.load_state_dict(state)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt and ckpt["scaler"]:
        try:
            scaler.load_state_dict(ckpt["scaler"])
        except Exception as e:
            print(f"[warn] scaler load failed: {e}")
    return ckpt.get("epoch", 0), ckpt.get("history", [])


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dataset", type=str, default="synthetic-toy",
                   choices=["wildtrack", "synth", "synthetic-toy"])
    p.add_argument("--data-root", type=str, default="./datasets/Wildtrack")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--channel-dim", type=int, default=64)
    p.add_argument("--r-v", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--use-tlb", action="store_true")
    p.add_argument("--use-sqb", action="store_true", default=True)
    p.add_argument("--no-sqb", action="store_false", dest="use_sqb")
    p.add_argument("--use-amp", action="store_true",
                   help="enable mixed precision (bf16 on Ampere+, else fp16)")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="enable gradient checkpointing to save VRAM")
    p.add_argument("--cuda", action="store_true", default=True)
    p.add_argument("--cpu", action="store_false", dest="cuda")
    p.add_argument("--dry-run", action="store_true",
                   help="2-step smoke test on toy data")
    p.add_argument("--save-dir", type=str, default="./runs")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=1, help="eval every N epochs")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.dry_run:
        args.dataset = "synthetic-toy"
        args.epochs = 1
        args.batch_size = 1
        args.channel_dim = 32
        args.num_heads = 2
        args.log_every = 1

    torch.manual_seed(args.seed)

    # Distributed setup
    rank, world_size, local_rank = setup_distributed()
    try:
        device = select_device(prefer_cuda=args.cuda, verbose=is_main_process())

        train_ds, val_ds, K, H_g, W_g, floor = build_dataset(args)
        if is_main_process():
            print(f"Dataset: {args.dataset}  train={len(train_ds)} val={len(val_ds)}")
            print(f"  K={K}, H_g={H_g}, W_g={W_g}, floor={floor}m")

        # DDP sampler
        train_sampler = None
        if is_distributed():
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_ds, num_replicas=world_size, rank=rank, shuffle=True,
            )

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size,
            shuffle=(train_sampler is None), sampler=train_sampler,
            collate_fn=collate,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate, num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model = LMVFuseDetectorGPU(
            num_cameras=K, channel_dim=args.channel_dim,
            r_v=args.r_v, num_heads=args.num_heads,
            H_g=H_g, W_g=W_g, use_tlb=args.use_tlb, use_sqb=args.use_sqb,
            floor_size_m=floor, use_grad_checkpoint=args.grad_checkpoint,
        ).to(device)

        if is_distributed():
            from torch.nn.parallel import DistributedDataParallel
            model = DistributedDataParallel(
                model, device_ids=[local_rank], output_device=local_rank,
            )

        if is_main_process():
            n_params = sum(p.numel() for p in model.parameters())
            print(f"Model parameters: {n_params / 1e6:.2f}M")
            if args.use_amp:
                print(f"Mixed precision: ENABLED")
            if args.grad_checkpoint:
                print(f"Gradient checkpointing: ENABLED")

        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        )
        scaler = make_grad_scaler(device, enabled=args.use_amp)

        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        start_epoch = 0
        history = []
        best_f1 = -1.0

        if args.resume:
            start_epoch, history = load_checkpoint(
                args.resume, model, opt, scaler, device,
            )
            if is_main_process():
                print(f"Resumed from {args.resume} at epoch {start_epoch}")

        global_step = 0
        for epoch in range(start_epoch, args.epochs):
            model.train()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            reset_vram_peak(device)
            epoch_start = time.time()
            epoch_loss, n_batches = 0.0, 0

            for batch_idx, batch in enumerate(train_loader):
                batch = batch_to_device(batch, device)
                with autocast_context(device, enabled=args.use_amp):
                    out = model(batch)
                    loss = occupancy_loss(out["occupancy_logits"], batch["occupancy"])

                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

                epoch_loss += loss.item()
                n_batches += 1
                global_step += 1

                if global_step % args.log_every == 0 and is_main_process():
                    vram = count_vram_usage(device)
                    print(f"  epoch {epoch} step {global_step} "
                          f"loss={loss.item():.4f} "
                          f"vram={vram['allocated_mb']:.0f}MB "
                          f"peak={vram['max_allocated_mb']:.0f}MB")

                if args.dry_run and global_step >= 2:
                    break

            if args.dry_run and global_step >= 2:
                break

            avg_train_loss = epoch_loss / max(n_batches, 1)

            if (epoch + 1) % args.eval_every == 0 and is_main_process():
                val_metrics = evaluate(model, val_loader, device, args.use_amp)
                epoch_t = time.time() - epoch_start
                vram = count_vram_usage(device)
                entry = {
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    **val_metrics,
                    "epoch_time_s": epoch_t,
                    "peak_vram_mb": vram["max_allocated_mb"],
                }
                history.append(entry)
                print(f"[epoch {epoch}] train_loss={avg_train_loss:.4f}  "
                      f"val_loss={val_metrics['loss']:.4f}  "
                      f"F1={val_metrics['f1']:.3f}  "
                      f"t={epoch_t:.1f}s  peak_vram={vram['max_allocated_mb']:.0f}MB")

                if val_metrics["f1"] > best_f1:
                    best_f1 = val_metrics["f1"]
                    save_checkpoint(save_dir / "best.pt", epoch, model, opt, scaler, history)
                    print(f"  saved best.pt (F1={best_f1:.3f})")

                save_checkpoint(save_dir / "last.pt", epoch, model, opt, scaler, history)

        if is_main_process():
            with open(save_dir / "history.json", "w") as f:
                json.dump(history, f, indent=2)
            print(f"\nTraining complete.")

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
