#!/usr/bin/env bash
# run_all_ablations.sh — run all five ablation scripts in sequence
# Usage:  bash run_all_ablations.sh
# Total run time: ~3-5 minutes on CPU.

set -e
cd "$(dirname "$0")"

echo "======================================================"
echo "  LMV-Fuse Ablation Suite"
echo "======================================================"
echo "Five ablations will run in sequence. Each writes its"
echo "results to ablation_*_results.json in this directory."
echo

t_start=$(date +%s)

echo ">>> [1/5] Summary dimension r_v (expected ~15s)"
python ablation_r_v.py
echo

echo ">>> [2/5] TLB buffer size (expected ~30s)"
python ablation_buffer_size.py
echo

echo ">>> [3/5] SQB sigma bandwidth (expected ~10s)"
python ablation_sigma.py
echo

echo ">>> [4/5] TLB × SQB component matrix (expected ~60s)"
python ablation_components.py --epochs 5 --num-samples 16
echo

echo ">>> [5/5] Extreme K scaling (expected ~60s)"
python ablation_scaling.py --K 4 8 16 --skip-full-beyond-K 16
echo

t_end=$(date +%s)
elapsed=$((t_end - t_start))

echo "======================================================"
echo "  All ablations complete in ${elapsed}s"
echo "======================================================"
echo "Results:"
for f in ablation_*_results.json; do
    if [ -f "$f" ]; then
        echo "  $f ($(wc -c < "$f") bytes)"
    fi
done
echo
echo "See README.md for interpretation of each ablation."
