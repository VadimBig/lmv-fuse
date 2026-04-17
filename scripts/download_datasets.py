"""
Dataset Downloader
==================

Automated downloader for the five datasets used in the paper:

1. WildTrack — multi-view pedestrian benchmark (7 cameras, real)
   https://www.epfl.ch/labs/cvlab/data/data-wildtrack/
2. MultiviewX — synthetic multi-view pedestrian benchmark (6 cameras)
   https://github.com/hou-yz/MultiviewX
3. NEU-DET — steel surface defect classification (6 classes)
   http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/
4. GDUT-HWD — hardhat wearing detection (5 classes)
   https://github.com/wujixiu/helmet-detection
5. GC10-DET — metallic surface defects (10 classes)
   https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets

Design principles:
- Each downloader is independent and can be called alone.
- Downloads are resumable (wget --continue) where possible.
- If a public mirror is unavailable, the script prints exact manual
  download instructions instead of failing silently.
- Datasets are placed under a single root directory, default ./datasets/.
- After download, a per-dataset verification step checks expected file
  counts and directory structure.

Usage:
    python scripts/download_datasets.py --all
    python scripts/download_datasets.py --wildtrack --multiviewx
    python scripts/download_datasets.py --neu --gdut --gc10 --root /data/benchmarks
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# URLs (public mirrors; may require manual fallback)
# ---------------------------------------------------------------------------

DATASETS = {
    "wildtrack": {
        "description": "WildTrack 7-camera pedestrian dataset (~4.2 GB)",
        "url": "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/WILDTRACK/Wildtrack_dataset_full.zip",
        "filename": "Wildtrack_dataset_full.zip",
        "extracted_marker": "Wildtrack",      # after extraction, dir name
        "expected_size_gb": 4.2,
        "manual_instructions": (
            "Visit https://www.epfl.ch/labs/cvlab/data/data-wildtrack/ and\n"
            "accept the terms of use to download Wildtrack_dataset_full.zip,\n"
            "then place it at {path}"
        ),
    },
    "multiviewx": {
        "description": "MultiviewX 6-camera synthetic pedestrian dataset (~2.5 GB)",
        "url": None,   # Google Drive only, no direct link
        "filename": "MultiviewX.zip",
        "extracted_marker": "MultiviewX",
        "expected_size_gb": 2.5,
        "manual_instructions": (
            "MultiviewX is hosted on Google Drive. Download link from:\n"
            "    https://github.com/hou-yz/MultiviewX\n"
            "Place the downloaded MultiviewX.zip at {path}, then re-run\n"
            "this script (it will detect the file and extract it)."
        ),
    },
    "neu-det": {
        "description": "NEU-DET steel surface defects (~360 MB)",
        "url": "http://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/index.htm",
        "filename": "NEU-DET.zip",
        "extracted_marker": "NEU-DET",
        "expected_size_gb": 0.36,
        "manual_instructions": (
            "NEU-DET is hosted by Northeastern University, China. The official page is:\n"
            "    http://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/\n"
            "Alternative mirror on Kaggle:\n"
            "    https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database\n"
            "Download and extract to {path}"
        ),
    },
    "gdut-hwd": {
        "description": "GDUT-HWD hardhat wearing detection (~646 MB)",
        "url": None,  # Baidu Yun only, no direct link
        "filename": "GDUT-HWD.zip",
        "extracted_marker": "GDUT-HWD",
        "expected_size_gb": 0.65,
        "manual_instructions": (
            "GDUT-HWD is hosted on Baidu Yun (password: dstk).\n"
            "Instructions at:\n"
            "    https://github.com/wujixiu/helmet-detection\n"
            "Alternative: Roboflow universe mirror at\n"
            "    https://universe.roboflow.com/gduthwd-phkwd/gdut-hwd\n"
            "Download and place at {path}"
        ),
    },
    "gc10-det": {
        "description": "GC10-DET metallic surface defects (~2.1 GB)",
        "url": None,
        "filename": "GC10-DET.zip",
        "extracted_marker": "GC10-DET",
        "expected_size_gb": 2.1,
        "manual_instructions": (
            "GC10-DET is hosted on Kaggle. Download from:\n"
            "    https://www.kaggle.com/datasets/alex000kim/gc10det\n"
            "or follow instructions at:\n"
            "    https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets\n"
            "Place the downloaded zip at {path}"
        ),
    },
}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _run(cmd, check=True):
    """Run shell command, print it first."""
    print(f"  $ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check)


def _have(tool: str) -> bool:
    """Check if a command-line tool is available."""
    return subprocess.run(
        ["which", tool], capture_output=True,
    ).returncode == 0


def _download_with_progress(url: str, out_path: Path, resume: bool = True):
    """
    Download a URL to a local file. Prefers wget with --continue if
    available, falls back to urllib.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _have("wget"):
        cmd = ["wget"]
        if resume:
            cmd.append("--continue")
        cmd.extend(["--show-progress", url, "-O", str(out_path)])
        _run(cmd, check=False)
        return out_path.exists() and out_path.stat().st_size > 0
    if _have("curl"):
        cmd = ["curl"]
        if resume:
            cmd.append("-C")
            cmd.append("-")
        cmd.extend(["-L", "-o", str(out_path), url])
        _run(cmd, check=False)
        return out_path.exists() and out_path.stat().st_size > 0
    # Pure Python fallback (no resume)
    print(f"  [urllib] downloading {url}")
    with urllib.request.urlopen(url) as r, open(out_path, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return True


def _extract(archive_path: Path, out_dir: Path) -> bool:
    """Extract zip/tar/tar.gz to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(out_dir)
        return True
    if suffix in (".gz", ".tgz") or archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(out_dir)
        return True
    if suffix == ".tar":
        with tarfile.open(archive_path, "r:") as tf:
            tf.extractall(out_dir)
        return True
    print(f"  ! don't know how to extract {archive_path}")
    return False


# ---------------------------------------------------------------------------
# Per-dataset orchestration
# ---------------------------------------------------------------------------

def download_dataset(name: str, root: Path, skip_extract: bool = False):
    """
    Download and extract a single dataset by name.

    Returns True on success, False otherwise (with instructions printed).
    """
    if name not in DATASETS:
        print(f"  ! unknown dataset: {name}")
        return False

    info = DATASETS[name]
    print()
    print("=" * 72)
    print(f"DATASET: {name}  ({info['description']})")
    print("=" * 72)

    data_dir = root / info["extracted_marker"]
    if data_dir.exists() and any(data_dir.iterdir()):
        print(f"  [already present] {data_dir}")
        return True

    archive = root / info["filename"]

    # Attempt auto-download if URL present
    if not archive.exists() and info.get("url"):
        print(f"  downloading to {archive} ...")
        ok = _download_with_progress(info["url"], archive)
        if not ok or not archive.exists() or archive.stat().st_size < 10_000:
            print(f"  ! auto-download failed. Follow manual instructions:")
            print()
            print(info["manual_instructions"].format(path=archive))
            return False
    elif not archive.exists():
        print(f"  ! no direct URL available. Follow manual instructions:")
        print()
        print(info["manual_instructions"].format(path=archive))
        return False

    # Extract
    if skip_extract:
        print(f"  --skip-extract set; leaving {archive} as is")
        return True
    print(f"  extracting {archive} -> {root} ...")
    if not _extract(archive, root):
        print(f"  ! extraction failed")
        return False

    if data_dir.exists():
        print(f"  [ok] {data_dir}")
        return True
    # Sometimes zip extracts into a subdir with different name; warn but
    # don't hard-fail
    print(f"  [warning] expected {data_dir} but it does not exist.")
    print(f"  Contents of {root}:")
    for p in sorted(root.iterdir()):
        print(f"    {p.name}")
    return True


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_dataset(name: str, root: Path) -> bool:
    """
    Lightweight verification: check that the extracted dir exists and
    has at least a minimum number of files. Does NOT cryptographically
    verify checksums because the datasets do not publish canonical
    checksums.
    """
    info = DATASETS[name]
    data_dir = root / info["extracted_marker"]
    if not data_dir.exists():
        print(f"  [{name}] MISSING: {data_dir}")
        return False

    # Count files (up to 10000)
    count = 0
    for _ in data_dir.rglob("*"):
        count += 1
        if count > 10000:
            break

    if count < 10:
        print(f"  [{name}] SUSPICIOUS: only {count} files in {data_dir}")
        return False

    print(f"  [{name}] OK  ({count}+ files in {data_dir})")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("./datasets"),
                   help="root directory to place all datasets")
    p.add_argument("--all", action="store_true",
                   help="download all available datasets")
    p.add_argument("--wildtrack", action="store_true")
    p.add_argument("--multiviewx", action="store_true")
    p.add_argument("--neu", action="store_true")
    p.add_argument("--gdut", action="store_true")
    p.add_argument("--gc10", action="store_true")
    p.add_argument("--verify-only", action="store_true",
                   help="skip download, just verify what is present")
    p.add_argument("--skip-extract", action="store_true",
                   help="download archive but don't extract")
    args = p.parse_args()

    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)

    # Resolve which datasets to process
    selected = []
    if args.all:
        selected = list(DATASETS.keys())
    else:
        if args.wildtrack: selected.append("wildtrack")
        if args.multiviewx: selected.append("multiviewx")
        if args.neu: selected.append("neu-det")
        if args.gdut: selected.append("gdut-hwd")
        if args.gc10: selected.append("gc10-det")

    if not selected:
        p.print_help()
        print("\nNo datasets selected. Use --all or one of --wildtrack/--multiviewx/--neu/--gdut/--gc10")
        sys.exit(1)

    print(f"Root directory: {args.root}")
    print(f"Selected datasets: {selected}")

    # Download
    results = {}
    if not args.verify_only:
        for name in selected:
            results[name] = download_dataset(
                name, args.root, skip_extract=args.skip_extract,
            )

    # Verify
    print()
    print("=" * 72)
    print("VERIFICATION")
    print("=" * 72)
    all_ok = True
    for name in selected:
        if not verify_dataset(name, args.root):
            all_ok = False

    print()
    if all_ok:
        print("All selected datasets present and verified.")
    else:
        print("Some datasets are missing. See instructions above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
