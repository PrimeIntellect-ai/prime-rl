#!/usr/bin/env bash
# One SFT run of one arm on this node's 8 GPUs, timed per optimizer step by the cuda_phases hook.
#
#   run.sh ARM_DIR RUN_NAME CACHE_NAME cold|warm [HOOK]
#
# ARM_DIR is a worktree checked out at the arm's commit, with its own venv. CACHE_NAME names the node-local compile
# caches (Inductor, Triton, CuTe DSL): cold empties them first, warm reuses what an earlier run of the same arm left.
# HOOK is the sitecustomize directory to put on PYTHONPATH: cuda_phases (default) or arg_log (records the arguments of
# main's compiled AdamW for adamw_cases.py). Runs land in $OUT.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
arm_dir=$1 run=$2 cache=$3 mode=$4 hook=${5:-cuda_phases}
out=${OUT:?set OUT to the directory the runs land in}
steps=${STEPS:-50}
cache_dir=/tmp/$USER/muon-fused-adamw/$cache
mkdir -p "$out"
if [ "$mode" = cold ]; then
    rm -rf "$cache_dir"
fi
mkdir -p "$cache_dir"

env_toml=$out/$run.env.toml
cat > "$env_toml" <<TOML
[env_vars]
TORCHINDUCTOR_CACHE_DIR = "$cache_dir/inductor"
TRITON_CACHE_DIR = "$cache_dir/triton"
CUTE_DSL_CACHE_DIR = "$cache_dir/cute_dsl"
TOML

nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active \
    --format=csv -lms 100 > "$out/$run.clocks.csv" &
smi=$!
trap 'kill $smi 2>/dev/null || true' EXIT

start=$(date +%s.%N)
(
    cd "$arm_dir"
    PYTHONPATH="$here/$hook" \
    CUDA_PHASES_OUT="$out/$run/cuda_phases" CUDA_PHASES=prime_rl.trainer.optim.muon:Muon.step \
    ARG_LOG_OUT="$out/$run/arg_log" ARG_LOG_TARGET=prime_rl.trainer.optim.muon:_adamw_ ARG_LOG_TENSOR_LAYOUT=1 \
        uv run --no-sync sft @ "$here/sft.toml" @ "$env_toml" \
        --output-dir "$out" --run.name "$run" --max-steps "$steps"
)
end=$(date +%s.%N)
printf '{"run": "%s", "arm_dir": "%s", "commit": "%s", "cache": "%s", "mode": "%s", "start": %s, "end": %s}\n' \
    "$run" "$arm_dir" "$(git -C "$arm_dir" rev-parse HEAD)" "$cache" "$mode" "$start" "$end" > "$out/$run.wall.json"
awk -v s="$start" -v e="$end" 'BEGIN { printf "{\"step\": 0, \"wall_s\": %.3f}\n", e - s }' > "$out/$run.wall.jsonl"
