#!/bin/bash
# Usage: run_e2e.sh <arm: default | fused_gather | copy_engine | copy_engine_fp8> <run name> <output dir> [sft args]
# Run from the root of the checkout under test. With SPREAD_ROUTING=1 it first applies spread_routing.diff to that
# checkout (use a scratch copy): force_balanced_routing then spreads each token's experts over the EP ranks. With
# FP32_CAST=1 it applies fp32_cast.diff, which casts the FP8 expert blocks from the fp32 master instead of its BF16
# rounding (the cast before the tie fix).
set -e
ARM=$1; NAME=$2; OUT=$3
HERE=$(dirname "$0")
case $ARM in
  default) MOE=() ;;
  fused_gather) MOE=(--model.moe.compute.backend fused_gather) ;;
  copy_engine) MOE=(--model.moe.compute.backend fused_gather --model.moe.dispatch.type copy_engine) ;;
  copy_engine_fp8)
    MOE=(--model.moe.compute.type deepgemm_fp8 --model.moe.compute.backend fused_gather
      --model.moe.compute.fp8_all_gather true --model.moe.dispatch.type copy_engine) ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
MOE_PY=src/prime_rl/trainer/models/layers/moe.py
if [ "${SPREAD_ROUTING:-0}" = 1 ] && ! grep -q _balanced_expert_order "$MOE_PY"; then
  patch -p1 < "$HERE/spread_routing.diff"
fi
CAST_PY=src/prime_rl/trainer/models/kernels/fp8_blocks.py
if [ "${FP32_CAST:-0}" = 1 ] && grep -q "to(tl.bfloat16).to(tl.float32)" "$CAST_PY"; then
  patch -p1 < "$HERE/fp32_cast.diff"
fi
TORCH_LOGS=recompiles uv run sft @ "$HERE/qwen3_30b_a3b.toml" "${MOE[@]}" \
  --output-dir "$OUT" --run.name "$NAME" --clean "${@:4}"
