"""
WildTrack Dataset Loader
=========================

PyTorch dataset for WildTrack (7 cameras, real pedestrians). Provides
the same interface as SynthIndustrialDataset so the two can be swapped
in training code without changes.

Expected directory layout (after extract via download_datasets.py):

    <root>/Wildtrack/
        Image_subsets/
            C1/00000000.png, 00000005.png, ...
            C2/...
            ... C7/
        calibrations/
            intrinsic_zero/
                intr_CVLab1.xml, ..., intr_CVLab7.xml
            extrinsic/
                extr_CVLab1.xml, ..., extr_CVLab7.xml
        annotations_positions/
            00000000.json, 00000005.json, ...

WildTrack annotations give per-frame lists of pedestrian positions in
a 480x1440 ground-plane grid (2.5cm cell size, 12m x 36m coverage).

Sample dict keys (matching SynthIndustrialDataset):
    frame_idx        : int
    images           : [K, 3, H, W] uint8
    intrinsics       : [K, 3, 3] float32
    extrinsics_R     : [K, 3, 3] float32
    extrinsics_t     : [K, 3] float32
    camera_centers   : [K, 3] float32
    occupancy        : [H_g, W_g] float32 (binary)
    target_xy_world  : [num_targets, 2] float32

This loader does not require the full calibration parsing machinery
of the MVDeTr codebase; for production use you may want to switch to
the MVDeTr reference loader (multiview_detector/datasets/wildtrack.py).
The loader here is intended for rapid prototyping, ablation, and CI.
"""
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset


# WildTrack standard constants
WILDTRACK_NUM_CAMERAS = 7
WILDTRACK_GRID_H = 480        # original ground-plane grid resolution
WILDTRACK_GRID_W = 1440
WILDTRACK_GRID_CELL_CM = 2.5
WILDTRACK_ORIGIN_X_CM = -300.0    # rough world-space origin in cm
WILDTRACK_ORIGIN_Y_CM = -900.0


class WildTrackDataset(Dataset):
    def __init__(
        self,
        root: str,
        mode: str = "train",
        train_fraction: float = 0.9,
        image_size: Optional[tuple] = None,
        grid_reduce: int = 4,
    ):
        """
        Parameters
        ----------
        root : str
            Path to the Wildtrack directory (containing Image_subsets/,
            calibrations/, annotations_positions/).
        mode : {"train", "val", "all"}
        train_fraction : float
            Fraction of frames to use for training (default 0.9).
        image_size : optional (H, W) tuple
            Resize RGB images to this size; if None, keep original.
        grid_reduce : int
            Downsample the ground-plane grid by this factor (default 4,
            giving 120x360 grid vs. 480x1440 original).
        """
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"{self.root} not found. Run "
                f"`python scripts/download_datasets.py --wildtrack` first."
            )
        self.image_size = image_size
        self.grid_reduce = grid_reduce
        self.H_g = WILDTRACK_GRID_H // grid_reduce
        self.W_g = WILDTRACK_GRID_W // grid_reduce

        # Discover frames
        img_dir = self.root / "Image_subsets" / "C1"
        if not img_dir.exists():
            raise FileNotFoundError(
                f"{img_dir} not found. WildTrack directory structure "
                f"does not match expected layout."
            )
        all_frames = sorted([
            int(p.stem) for p in img_dir.glob("*.png")
        ])

        # Train/val split
        n_train = int(len(all_frames) * train_fraction)
        if mode == "train":
            self.frames = all_frames[:n_train]
        elif mode == "val":
            self.frames = all_frames[n_train:]
        else:
            self.frames = all_frames

        # Parse per-camera calibration (static across frames)
        self.calibrations = self._load_calibrations()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx: int):
        frame_idx = self.frames[idx]
        frame_str = f"{frame_idx:08d}"

        # Images
        images = []
        for c in range(1, WILDTRACK_NUM_CAMERAS + 1):
            img_path = self.root / "Image_subsets" / f"C{c}" / f"{frame_str}.png"
            images.append(self._load_png(img_path))
        images = torch.stack(images, dim=0)                 # [K, 3, H, W]

        # Calibrations
        intrinsics = torch.stack(
            [c["K"] for c in self.calibrations], dim=0,
        )                                                    # [K, 3, 3]
        R = torch.stack(
            [c["R"] for c in self.calibrations], dim=0,
        )                                                    # [K, 3, 3]
        t = torch.stack(
            [c["t"] for c in self.calibrations], dim=0,
        )                                                    # [K, 3]
        centers = torch.stack(
            [c["world_center"] for c in self.calibrations], dim=0,
        )                                                    # [K, 3]

        # Annotations: list of dicts with positionID in [0, 480*1440)
        ann_path = self.root / "annotations_positions" / f"{frame_str}.json"
        with open(ann_path) as f:
            annotations = json.load(f)

        # Build occupancy grid and target list
        occupancy = torch.zeros(self.H_g, self.W_g, dtype=torch.float32)
        target_xy_list = []
        for ann in annotations:
            pos_id = ann.get("positionID", -1)
            if pos_id < 0:
                continue
            # WildTrack convention: positionID = gy * W_g_full + gx
            gy_full = pos_id // WILDTRACK_GRID_W
            gx_full = pos_id % WILDTRACK_GRID_W
            gy = gy_full // self.grid_reduce
            gx = gx_full // self.grid_reduce
            if 0 <= gy < self.H_g and 0 <= gx < self.W_g:
                occupancy[gy, gx] = 1.0
            # World coords (cm) -> m
            world_x = (WILDTRACK_ORIGIN_X_CM + gx_full * WILDTRACK_GRID_CELL_CM) / 100
            world_y = (WILDTRACK_ORIGIN_Y_CM + gy_full * WILDTRACK_GRID_CELL_CM) / 100
            target_xy_list.append([world_x, world_y])

        target_xy = torch.tensor(target_xy_list, dtype=torch.float32) \
            if target_xy_list else torch.zeros(0, 2)

        return {
            "frame_idx": frame_idx,
            "images": images,
            "intrinsics": intrinsics,
            "extrinsics_R": R,
            "extrinsics_t": t,
            "camera_centers": centers,
            "occupancy": occupancy,
            "target_xy_world": target_xy,
        }

    # -------------------------------------------------------------------
    def _load_png(self, path: Path) -> torch.Tensor:
        try:
            from torchvision.io import read_image
            img = read_image(str(path))
            if self.image_size is not None:
                img = torch.nn.functional.interpolate(
                    img.unsqueeze(0).float(), size=self.image_size,
                    mode="bilinear", align_corners=False,
                )[0].to(torch.uint8)
            return img
        except ImportError:
            from PIL import Image
            import numpy as np
            img = Image.open(path).convert("RGB")
            if self.image_size is not None:
                img = img.resize(
                    (self.image_size[1], self.image_size[0]),
                    Image.BILINEAR,
                )
            arr = np.asarray(img).copy()
            return torch.from_numpy(arr).permute(2, 0, 1)

    # -------------------------------------------------------------------
    def _load_calibrations(self):
        """Parse WildTrack's XML calibration files."""
        calibs = []
        for c in range(1, WILDTRACK_NUM_CAMERAS + 1):
            intr_path = self.root / "calibrations" / "intrinsic_zero" / f"intr_CVLab{c}.xml"
            extr_path = self.root / "calibrations" / "extrinsic" / f"extr_CVLab{c}.xml"

            if not intr_path.exists() or not extr_path.exists():
                # Fallback: synthetic calibration if XMLs missing (for CI/testing)
                K = torch.eye(3, dtype=torch.float32) * 100
                K[2, 2] = 1
                R = torch.eye(3, dtype=torch.float32)
                t = torch.zeros(3, dtype=torch.float32)
                center = torch.zeros(3, dtype=torch.float32)
                calibs.append({"K": K, "R": R, "t": t, "world_center": center})
                continue

            K = self._parse_opencv_xml_matrix(intr_path, "camera_matrix")
            rvec = self._parse_opencv_xml_matrix(extr_path, "rvec")
            tvec = self._parse_opencv_xml_matrix(extr_path, "tvec")
            # rvec is [3, 1] or [1, 3], convert to rotation matrix via Rodrigues
            R_mat = self._rodrigues(rvec.flatten())
            t_vec = tvec.flatten()
            # World center: -R^T t
            center = -R_mat.transpose(0, 1) @ t_vec

            calibs.append({
                "K": K.to(torch.float32),
                "R": R_mat.to(torch.float32),
                "t": t_vec.to(torch.float32),
                "world_center": center.to(torch.float32),
            })
        return calibs

    def _parse_opencv_xml_matrix(self, path: Path, name: str) -> torch.Tensor:
        """Parse an OpenCV-style XML <Matrix> element into a tensor."""
        tree = ET.parse(path)
        root = tree.getroot()
        node = root.find(name)
        if node is None:
            raise ValueError(f"element '{name}' not found in {path}")
        rows = int(node.find("rows").text)
        cols = int(node.find("cols").text)
        data_str = node.find("data").text.strip().split()
        values = [float(x) for x in data_str]
        return torch.tensor(values).reshape(rows, cols)

    def _rodrigues(self, rvec: torch.Tensor) -> torch.Tensor:
        """Rodrigues' rotation formula: rotation vector -> 3x3 matrix."""
        theta = torch.linalg.vector_norm(rvec)
        if theta.item() < 1e-8:
            return torch.eye(3, dtype=rvec.dtype)
        k = rvec / theta
        K_cross = torch.tensor([
            [0, -k[2], k[1]],
            [k[2], 0, -k[0]],
            [-k[1], k[0], 0],
        ], dtype=rvec.dtype)
        I = torch.eye(3, dtype=rvec.dtype)
        return I + torch.sin(theta) * K_cross \
             + (1 - torch.cos(theta)) * (K_cross @ K_cross)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        root = sys.argv[1]
        ds = WildTrackDataset(root=root, mode="train", image_size=(270, 480))
        print(f"WildTrack: {len(ds)} frames, K={WILDTRACK_NUM_CAMERAS}")
        sample = ds[0]
        print(f"  images:          {tuple(sample['images'].shape)}")
        print(f"  intrinsics:      {tuple(sample['intrinsics'].shape)}")
        print(f"  occupancy:       {tuple(sample['occupancy'].shape)}")
        print(f"  targets:         {tuple(sample['target_xy_world'].shape)}")
        print(f"  camera_centers:  {tuple(sample['camera_centers'].shape)}")
    else:
        print("WildTrackDataset: module imports OK")
        print("Usage:  python wildtrack_loader.py /path/to/Wildtrack")
