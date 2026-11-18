#!/bin/bash
# Usage: sweep.sh <out dir> [ac modes, default "none full selective"]
# Run from the root of the checkout under test on one node of 8 SM90 GPUs. SHARED and TOKENS select the shared expert
# widths and tokens per GPU, ROUNDS and ITERS the timing. BENCH_ARGS passes extra bench arguments, e.g.
# BENCH_ARGS="--fsdp --arms default copy_engine+fused_gather copy_engine+fp8_fused_gather".
set -e
OUT=$1; shift
MODES=${*:-none full selective}
ROUNDS=${ROUNDS:-5}; ITERS=${ITERS:-20}; SHARED=${SHARED:-0 2048}; TOKENS=${TOKENS:-8192 16384}
mkdir -p "$OUT"
for SHARED_WIDTH in $SHARED; do
  for TOKENS_PER_GPU in $TOKENS; do
    for AC in $MODES; do
      NAME=shared${SHARED_WIDTH}-tokens${TOKENS_PER_GPU}-ac${AC}
      export TRITON_CACHE_DIR=$OUT/cache/$NAME/triton TORCHINDUCTOR_CACHE_DIR=$OUT/cache/$NAME/inductor
      rm -rf "$OUT/cache/$NAME"
      TORCH_LOGS=recompiles uv run torchrun --nproc-per-node=8 benchmarks/scripts/copy_engine/bench_copy_engine.py \
        --num-experts 128 --top-k 8 --hidden 2048 --intermediate 768 --shared-intermediate "$SHARED_WIDTH" \
        --tokens-per-rank "$TOKENS_PER_GPU" --ac "$AC" --rounds "$ROUNDS" --iters "$ITERS" \
        --per-iteration-out "$OUT/$NAME" ${BENCH_ARGS:-} > "$OUT/$NAME.log" 2>&1
      grep -E "median|/ copy" "$OUT/$NAME.log" | sed "s/^/$NAME  /"
    done
  done
done
