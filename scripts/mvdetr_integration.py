"""
MVDeTr Integration Starter
===========================

This script documents and partially automates the integration of
LMV-Fuse into the MVDeTr multi-view pedestrian detection pipeline
(Hou & Zheng, ACM MM 2021). The goal is to produce the first real
WildTrack and MultiviewX numbers for Table 1 and Table 2 of the paper.

Run this script on a machine with:
    - NVIDIA GPU with >=8GB VRAM (2080Ti or better)
    - Ubuntu 20.04+ with CUDA 11.8+
    - conda or pyenv for a clean Python 3.9 environment
    - wget, git, tar installed

The script DOES NOT run training or inference (those are separate
commands below); it only clones the MVDeTr repository, downloads the
datasets, patches MVDeTr to accept our module, and verifies that
everything imports correctly.

Expected total setup time: 30-60 minutes (dominated by WildTrack
download, ~4 GB).
"""
import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration (override via command-line flags)
# ---------------------------------------------------------------------------

MVDETR_REPO = "https://github.com/hou-yz/MVDeTr.git"
WILDTRACK_URL = "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/WILDTRACK/Wildtrack_dataset_full.zip"
MULTIVIEWX_NOTE = (
    "MultiviewX is hosted on Google Drive by the MVDet authors. See "
    "https://github.com/hou-yz/MVDet for the current link. The script "
    "will print instructions rather than attempting an automated download."
)

# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def step(n, title):
    print()
    print("=" * 72)
    print(f"STEP {n}: {title}")
    print("=" * 72)


def run(cmd, cwd=None, check=True):
    print(f"  $ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    if cwd:
        print(f"    (cwd: {cwd})")
    result = subprocess.run(
        cmd, cwd=cwd, shell=isinstance(cmd, str),
        check=check, capture_output=False,
    )
    return result.returncode == 0


def check_env():
    step(0, "Environment check")
    ok = True
    try:
        import torch
        print(f"  torch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  cuda: available, {torch.cuda.get_device_name(0)}")
        else:
            print("  cuda: NOT AVAILABLE (will not be able to train)")
            ok = False
    except ImportError:
        print("  torch: NOT INSTALLED")
        ok = False

    for tool in ("git", "wget", "unzip"):
        result = subprocess.run(["which", tool], capture_output=True)
        if result.returncode != 0:
            print(f"  {tool}: NOT FOUND -- please install")
            ok = False
        else:
            print(f"  {tool}: found at {result.stdout.decode().strip()}")

    return ok


def clone_mvdetr(workdir: Path):
    step(1, "Clone MVDeTr repository")
    target = workdir / "MVDeTr"
    if target.exists():
        print(f"  {target} already exists, skipping clone")
        return target
    run(["git", "clone", MVDETR_REPO, str(target)])
    print(f"  cloned into {target}")
    return target


def download_wildtrack(workdir: Path):
    step(2, "Download WildTrack dataset (~4 GB)")
    data_dir = workdir / "data" / "Wildtrack"
    if data_dir.exists() and any(data_dir.iterdir()):
        print(f"  {data_dir} already populated, skipping download")
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = workdir / "Wildtrack_dataset_full.zip"
    if not zip_path.exists():
        print(f"  downloading to {zip_path} ...")
        print(f"  (this typically takes 10-20 minutes depending on bandwidth)")
        ok = run(["wget", "-c", WILDTRACK_URL, "-O", str(zip_path)], check=False)
        if not ok:
            print(f"  ! download failed. Please download manually from:")
            print(f"    {WILDTRACK_URL}")
            print(f"    and place the .zip at {zip_path}")
            return None

    print(f"  unzipping ...")
    run(["unzip", "-q", str(zip_path), "-d", str(data_dir.parent)])
    return data_dir


def note_multiviewx(workdir: Path):
    step(3, "MultiviewX dataset")
    print(textwrap.dedent(f"""
    {MULTIVIEWX_NOTE}

    Once downloaded, place it at:
        {workdir / 'data' / 'MultiviewX'}
    """).strip())


def patch_mvdetr(mvdetr_dir: Path, lmv_fuse_src: Path):
    step(4, "Patch MVDeTr to use LMV-Fuse as cross-view aggregator")
    print(textwrap.dedent(f"""
    MVDeTr's cross-view aggregation lives in:
        {mvdetr_dir}/multiview_detector/models/mvdetr.py
    specifically in the `ShadowTransformer` module and its call site in
    `MVDeTr.forward()`.

    Recommended integration strategy (minimal invasiveness):

    1. Add a symbolic link from MVDeTr's tree to our module so imports work:

        ln -s {lmv_fuse_src.resolve()} {mvdetr_dir}/multiview_detector/models/lmv_fuse

    2. Create a wrapper
        {mvdetr_dir}/multiview_detector/models/lmv_mvdetr.py
    that subclasses MVDeTr and replaces the shadow-transformer call with
    a call to our LMVFuse module. The wrapper must:

        a) reshape the per-view BEV features from MVDeTr's
           [B, K*C, H_g, W_g] ground-plane stack to [B, K, n, d] with
           n = H_g * W_g, d = C;

        b) apply LMVFuse;

        c) reshape back to [B, K*C, H_g, W_g] for the decoder.

    3. Register the wrapper in the training CLI:
        python main.py -d wildtrack --model lmv_mvdetr ...

    The script `scripts/lmv_mvdetr_wrapper.py` (next file) contains a
    working skeleton of the wrapper with the correct tensor shapes.
    """).strip())


def smoke_test(mvdetr_dir: Path):
    step(5, "Smoke test: import MVDeTr and LMV-Fuse together")
    code = textwrap.dedent("""
    import sys
    sys.path.insert(0, '%s')
    sys.path.insert(0, '%s')

    import torch

    # LMV-Fuse must import cleanly
    from lmv_fuse import LMVFuse, LMVFuseConfig, TemporalLateBinding, TLBConfig
    cfg = LMVFuseConfig(d=128, r_v=4, num_heads=4)
    mod = LMVFuse(cfg)
    F = torch.randn(1, 4, 100, 128)
    y = mod(F)
    assert y.shape == F.shape
    print("lmv_fuse import + forward: OK")

    # MVDeTr must import (we do NOT run its model here; we just check imports
    # work so that the wrapper can pull it in).
    try:
        from multiview_detector.datasets.wildtrack import Wildtrack
        print("multiview_detector.datasets: OK")
    except Exception as e:
        print(f"multiview_detector import failed: {type(e).__name__}: {e}")
        print("This is expected if you haven't installed MVDeTr's pip deps yet.")
    """) % (
        str(Path(__file__).resolve().parent.parent),
        str(mvdetr_dir.resolve()),
    )
    cmd = [sys.executable, "-c", code]
    run(cmd, check=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workdir", type=Path, default=Path("./mvdetr_integration"),
                   help="working directory for clones and downloads")
    p.add_argument("--skip-download", action="store_true",
                   help="skip WildTrack download (useful if already present)")
    p.add_argument("--check-only", action="store_true",
                   help="only run environment check")
    args = p.parse_args()

    args.workdir = args.workdir.resolve()
    args.workdir.mkdir(parents=True, exist_ok=True)

    if not check_env():
        print()
        print("Environment check failed. Install missing tools and retry.")
        sys.exit(1)

    if args.check_only:
        return

    mvdetr_dir = clone_mvdetr(args.workdir)

    if not args.skip_download:
        download_wildtrack(args.workdir)
    note_multiviewx(args.workdir)

    lmv_fuse_src = Path(__file__).resolve().parent.parent / "lmv_fuse"
    patch_mvdetr(mvdetr_dir, lmv_fuse_src)
    smoke_test(mvdetr_dir)

    print()
    print("Setup complete. Next steps:")
    print("  1. Install MVDeTr pip dependencies:")
    print("       cd mvdetr_integration/MVDeTr && pip install -r requirements.txt")
    print("  2. Build the deformable transformer op for MVDeTr:")
    print("       cd multiview_detector/models/ops && bash make.sh")
    print("  3. Create the wrapper following the skeleton in lmv_mvdetr_wrapper.py")
    print("  4. Run a baseline MVDeTr training to confirm the environment works:")
    print("       python main.py -d wildtrack --batch_size 1 --epochs 1")
    print("  5. Run with the LMV-Fuse wrapper.")


if __name__ == "__main__":
    main()
