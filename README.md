# LMV-Fuse: Linear-Complexity Multi-Camera Feature Fusion

[![CI](https://github.com/VadimBig/lmv-fuse/actions/workflows/ci.yml/badge.svg)](https://github.com/VadimBig/lmv-fuse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Reference implementation of the paper **"Linear-Complexity Multi-Camera
Feature Fusion for Distributed Industrial Monitoring: Efficient
Aggregation with Temporal Alignment and Spatial Query Binding"**,
targeted at [_Information Fusion_](https://www.sciencedirect.com/journal/information-fusion) (Elsevier).

**Key contributions:**

1. **LMV-Fuse** — cross-view aggregation with $\mathcal{O}(nKr_v d + K^2r_v^2 d)$
   complexity (linear in $K$ for $n \gg Kr_v$), replacing the $\mathcal{O}((nK)^2 d)$
   full cross-view attention used by MVDeTr and BEV-SUSHI.

2. **Temporal Late Binding (TLB)** — per-camera ring buffers with a
   learned temporal kernel that handles asynchronous arrivals without
   assuming global synchronization.

3. **Spatial Query Binding (SQB)** — Gaussian distance-dependent attention
   bias from camera calibration, at the ground-plane query step.

**Headline numbers** (verified by the test suite and ablations):
- **Wall-clock speedup** over full cross-view attention: **3.3× at K=2**, rising to **33× at K=8** (CPU, n=400, d=128).
- **Attention-core FLOPs ratio**: **6400× at K=8** (attention matmul only); **34× at full transformer-block level** including per-token FFN.
- **Linear K scaling** confirmed: LMV grows 1.37× at K:2→8 vs full CV-attn growing 13.8×.
- **TLB improves accuracy** by **63% at Δ=300ms** under async out-of-order arrivals.
- **27 unit tests + 5 ablations + 11 GPU tests** all pass.

---

## Quickstart (CPU)

```bash
git clone https://github.com/VadimBig/lmv-fuse.git
cd lmv-fuse

# Install as editable package
pip install -e .

# Run all tests (~30 seconds, CPU)
bash run_all_tests.sh

# Or via pytest
pytest tests/ -m "not gpu"

# End-to-end training dry-run on toy in-memory data (~10 seconds)
python scripts/train_end_to_end.py --dry-run
```

---

## Quickstart (GPU)

```bash
# Install with GPU extras (make sure torch was built with CUDA)
pip install -e ".[gpu]"

# Run GPU-specific tests
pytest tests/test_gpu.py -v

# Full training with mixed precision on a single GPU
python scripts/train_gpu.py \
    --dataset wildtrack \
    --data-root ./datasets/Wildtrack \
    --epochs 20 --batch-size 2 --lr 1e-4 \
    --channel-dim 128 --use-amp

# Multi-GPU via torchrun
torchrun --standalone --nproc_per_node=2 scripts/train_gpu.py \
    --dataset wildtrack --data-root ./datasets/Wildtrack \
    --epochs 20 --batch-size 2 --lr 2e-4 --use-amp

# Resume from checkpoint
python scripts/train_gpu.py --resume ./runs/last.pt
```

GPU trainer features:

- **Mixed precision**: bfloat16 on Ampere+ (compute capability ≥ 8.0),
  fp16 with GradScaler on older GPUs
- **Gradient checkpointing** (`--grad-checkpoint`): ~2× VRAM savings
  for large batch sizes
- **Distributed training**: works under `torchrun`
- **Auto-resume**: `last.pt` saved every epoch, `best.pt` saved when
  val F1 improves
- **VRAM tracking**: peak memory logged per epoch

---

## Datasets

All five benchmark datasets are downloaded via one script:

```bash
# Auto-download what's publicly reachable (WildTrack); falls back to
# manual instructions for Google Drive / Baidu Yun / Kaggle entries
python scripts/download_datasets.py --all --root ./datasets

# Or individually
python scripts/download_datasets.py --wildtrack --root ./datasets
python scripts/download_datasets.py --neu --gdut --gc10 --root ./datasets

# Verify what's already present (no download)
python scripts/download_datasets.py --all --verify-only --root ./datasets
```

| Dataset | Cameras | Size | Use |
|---|---|---|---|
| WildTrack | 7 | 4.2 GB | Main benchmark, real pedestrians |
| MultiviewX | 6 | 2.5 GB | Synthetic counterpart to WildTrack |
| NEU-DET | — | 360 MB | Steel surface defect textures for industrial scene |
| GDUT-HWD | — | 646 MB | Hardhat worker textures |
| GC10-DET | — | 2.1 GB | Metallic defect reference dataset |

For WildTrack, accept the EPFL terms at
https://www.epfl.ch/labs/cvlab/data/data-wildtrack/ before the
downloader will work.

---

## Synthetic industrial scene

Generate a custom multi-camera scene with Blender for domain-specific
evaluation:

```bash
# Requires Blender 4.x
blender --background --python scripts/blender_industrial_scene.py -- \
        --K 7 --num_frames 500 --output_dir ./synth_industrial

# Train on the generated data
python scripts/train_gpu.py \
    --dataset synth --data-root ./synth_industrial \
    --epochs 20 --batch-size 2 --use-amp
```

The scene composes NEU-DET defect textures and GDUT-HWD hardhat-colored
worker mannequins, exports per-camera calibration (K/R/t), and writes
ground-truth occupancy maps at 20×20 resolution.

---

## Ablation studies

Reproduce Tables 5-8 and Figure 4 of the paper:

```bash
cd scripts/ablations
bash run_all_ablations.sh
```

Each ablation writes a JSON file (`ablation_*_results.json`) with the
raw numbers. Takes about 2 minutes on CPU.

See [`scripts/ablations/README.md`](scripts/ablations/README.md) for
interpretation of each ablation.

---

## Repository layout

```
lmv-fuse/
├── pyproject.toml               ← package definition
├── requirements.txt             ← runtime deps
├── requirements-dev.txt         ← dev deps (pytest, ruff, etc.)
├── run_all_tests.sh             ← one-command test runner
├── LICENSE                      ← MIT
├── CONTRIBUTING.md
├── README.md                    ← this file
│
├── lmv_fuse/                    ← installable Python package
│   ├── __init__.py
│   ├── module.py                LMV-Fuse + FullCrossViewAttn baseline
│   ├── tlb.py                   Temporal Late Binding
│   ├── ground_plane.py          Ground-Plane Attention + SQB
│   ├── detection_head.py        Occupancy decoder
│   └── gpu_utils.py             Mixed precision, VRAM, Flash-Attn wrapper
│
├── tests/                       ← 27 CPU + 11 GPU unit tests
│   ├── test_lmv_fuse.py
│   ├── test_tlb.py
│   ├── test_ground_plane.py
│   ├── test_detection_head.py
│   └── test_gpu.py              (marked @pytest.mark.gpu)
│
├── scripts/
│   ├── train_end_to_end.py      CPU-friendly trainer
│   ├── train_gpu.py             GPU-optimized trainer (AMP, DDP)
│   ├── download_datasets.py     dataset auto-downloader
│   ├── wildtrack_loader.py      WildTrack PyTorch dataset
│   ├── synth_industrial_loader.py
│   ├── blender_industrial_scene.py
│   ├── complexity_sweep.py
│   ├── tlb_robustness.py
│   ├── low_rank_validation.py
│   ├── lmv_mvdetr_wrapper.py    MVDeTr integration (2 variants)
│   ├── mvdetr_integration.py    MVDeTr setup automation
│   └── ablations/
│       ├── run_all_ablations.sh
│       ├── ablation_r_v.py
│       ├── ablation_buffer_size.py
│       ├── ablation_sigma.py
│       ├── ablation_components.py
│       └── ablation_scaling.py
│
└── .github/workflows/
    ├── ci.yml                   CPU CI (lint + tests + ablations)
    └── gpu.yml                  GPU CI (self-hosted runner)
```

---

## Running GitHub Actions CI locally

The CI runs automatically on push/PR. To test locally before pushing:

```bash
# Simulate the CPU test job
pip install -r requirements-dev.txt
pip install -e .
ruff check lmv_fuse tests
pytest tests/ -m "not gpu"
python scripts/train_end_to_end.py --dry-run

# Simulate the ablation job
bash scripts/ablations/run_all_ablations.sh

# Simulate the package build job
pip install build
python -m build
ls dist/
```

---

## GPU CI (self-hosted runner)

The GPU workflow in `.github/workflows/gpu.yml` requires a self-hosted
GitHub Actions runner with:
- Linux (Ubuntu 22.04+)
- NVIDIA GPU with CUDA ≥ 11.8
- Python 3.11
- `nvidia-smi` command-line tool

To register one, follow
https://docs.github.com/en/actions/hosting-your-own-runners
and add the labels `self-hosted, gpu` to the runner.

If no GPU runner is configured, the workflow no-ops (doesn't fail the
build).

---

## Citing

If you use this code, please cite the paper (bibtex entry to be added
after publication). A placeholder for now:

```bibtex
@article{petrosian2026lmvfuse,
    title = {Linear-Complexity Multi-Camera Feature Fusion for
             Distributed Industrial Monitoring: Efficient Aggregation
             with Temporal Alignment and Spatial Query Binding},
    author = {Petrosian, Ovanes and Xu, Hongfan and
              Bikbulatov, Vadim and Mikheev, Vikenty},
    journal = {Information Fusion},
    year = {2026},
    note = {Under review}
}
```

---

## License

MIT (see [LICENSE](LICENSE)).
