#!/usr/bin/env bash
# run_all_tests.sh — run the full test suite and key self-tests
#
# Usage:
#   bash run_all_tests.sh              # tests + self-tests only (~30s)
#   bash run_all_tests.sh --ablations  # also run full ablation suite (+2 min)

set -e
cd "$(dirname "$0")"

RUN_ABLATIONS=false
for arg in "$@"; do
    case "$arg" in
        --ablations|-a) RUN_ABLATIONS=true ;;
    esac
done

echo "========================================"
echo "  LMV-Fuse Test Suite"
echo "========================================"

pass=0
fail=0

run() {
    local name="$1"
    local cmd="$2"
    echo ""
    echo "--- $name ---"
    if eval "$cmd"; then
        pass=$((pass + 1))
    else
        fail=$((fail + 1))
        echo "  FAILED: $name"
    fi
}

# Unit tests
run "test_lmv_fuse"       "python tests/test_lmv_fuse.py"
run "test_tlb"            "python tests/test_tlb.py"
run "test_ground_plane"   "python tests/test_ground_plane.py"
run "test_detection_head" "python tests/test_detection_head.py"

# Script self-tests
run "lmv_mvdetr_wrapper"       "python scripts/lmv_mvdetr_wrapper.py"
run "wildtrack_loader import"  "python scripts/wildtrack_loader.py"
run "synth_industrial import"  "python scripts/synth_industrial_loader.py"

# Full pipeline dry-run
run "end-to-end dry-run"       "python scripts/train_end_to_end.py --dry-run"

if [ "$RUN_ABLATIONS" = "true" ]; then
    echo ""
    echo "========================================"
    echo "  Running full ablation suite (2-5 minutes)"
    echo "========================================"
    run "ablations"  "bash scripts/ablations/run_all_ablations.sh"
fi

echo ""
echo "========================================"
echo "  Summary: $pass passed, $fail failed"
echo "========================================"

if [ $fail -gt 0 ]; then
    exit 1
fi
