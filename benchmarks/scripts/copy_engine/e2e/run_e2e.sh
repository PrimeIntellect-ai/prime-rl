#!/bin/bash
# Usage: run_e2e.sh <arm: default | fused_gather | copy_engine> <run name> <output dir> [sft args]
# Run from the root of the checkout under test.
set -e
ARM=$1; NAME=$2; OUT=$3
case $ARM in
  default) MOE=() ;;
  fused_gather) MOE=(--model.moe.compute.backend fused_gather) ;;
  copy_engine) MOE=(--model.moe.compute.backend fused_gather --model.moe.dispatch.type copy_engine) ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
TORCH_LOGS=recompiles uv run sft @ "$(dirname "$0")/qwen3_30b_a3b.toml" "${MOE[@]}" \
  --output-dir "$OUT" --run.name "$NAME" --clean "${@:4}"
