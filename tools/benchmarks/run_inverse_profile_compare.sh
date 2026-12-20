#!/usr/bin/env bash
set -u
cd ~/Pkg/ANTsTorch
export PYTHONPATH=$HOME/Pkg/syntx/src:$HOME/Pkg/ANTsTorch
OUT=~/Desktop/mindboggle_mps_90_all/regadam
AFF=$OUT/antstorch_canonical_affines
DATA=~/Data/Public/Mindboggle/Volumes

for model in gaussian_regadam navier_regadam; do
  for method in anderson hybrid_lm; do
    echo "=== $(date '+%F %T') start $model / $method ==="
    python3 tools/benchmarks/profile_inverse_timing.py \
      --pair 0 --model "$model" --device mps \
      --data-dir "$DATA" --canonical-affine-dir "$AFF" \
      --inverse-method "$method" \
      > "$OUT/profile_pair0_${model}_${method}.txt" 2>&1
    echo "=== $(date '+%F %T') end $model / $method (exit $?) ==="
  done
done
echo "=== all done ==="
