#!/bin/bash
# Usage: sweep.sh <out dir> [ac modes, default "none full selective"]
# Run from the root of the checkout under test on one node of 8 SM90 GPUs.
set -e
OUT=$1; shift
MODES=${*:-none full selective}
ROUNDS=${ROUNDS:-5}; ITERS=${ITERS:-20}
mkdir -p "$OUT"
for SHARED in 0 2048; do
  for TOKENS in 8192 16384; do
    for AC in $MODES; do
      NAME=shared${SHARED}-tokens${TOKENS}-ac${AC}
      export TRITON_CACHE_DIR=$OUT/cache/$NAME/triton TORCHINDUCTOR_CACHE_DIR=$OUT/cache/$NAME/inductor
      rm -rf "$OUT/cache/$NAME"
      uv run torchrun --nproc-per-node=8 benchmarks/scripts/copy_engine/bench_copy_engine.py \
        --num-experts 128 --top-k 8 --hidden 2048 --intermediate 768 --shared-intermediate "$SHARED" \
        --tokens-per-rank "$TOKENS" --ac "$AC" --rounds "$ROUNDS" --iters "$ITERS" > "$OUT/$NAME.log" 2>&1
      grep -E "median|/ copy" "$OUT/$NAME.log" | sed "s/^/$NAME  /"
    done
  done
done
