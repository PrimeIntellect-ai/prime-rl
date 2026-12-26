#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 && ! ( $# == 4 && ( $4 == --smoke || $4 == --profile-casts ) ) ]]; then
    echo "Usage: $0 MAIN_WORKTREE PR_WORKTREE OUTPUT_DIR [--smoke|--profile-casts]" >&2
    exit 2
fi

main=$(realpath "$1")
pr=$(realpath "$2")
output=$(realpath -m "$3")
scripts=$(realpath "$(dirname "$0")")
mode=${4:-}
recipe=recipes/deepseek-v4-flash-0731
mkdir -p "$output"

check_commit() {
    if [[ $(git -C "$1" rev-parse HEAD) != "$2" ]]; then
        echo "Expected $1 at $2" >&2
        exit 1
    fi
}

check_commit "$main" a38e62800099e5f7a485a0d767c94afee782da22
check_commit "$pr" 85147771244072ef5dcc03526afeea54760407c4

run_arm() (
    cd "$1"
    name=$2
    shift 2
    echo "Starting $name at $(git rev-parse HEAD)"
    export PYTHONPATH="$PWD/deps/prime-kernels"
    if [[ $mode == --profile-casts ]]; then
        export PYTHONPATH="$scripts/profile_casts:$PYTHONPATH"
    fi
    export PRL_RUN_ID
    PRL_RUN_ID=$(cat /proc/sys/kernel/random/uuid)
    run_dir="$output/$name"
    cache=$(mktemp -d)
    export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
    trap 'rm -rf "$cache"' EXIT

    uv run --no-sync rl @ "$recipe/rl.toml" @ "$recipe/gpu/rl/b200.toml" @ recipes/data/rl/fake.toml @ "$scripts/ab.toml" \
        --output-dir "$output" --run.name "$name" --dry-run "$@"
    uv run --no-sync prepare-attempt rl @ "$run_dir/launcher/bundles/$PRL_RUN_ID/resolved/rl.json"
    nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active \
        --format=csv -lms 500 > "$run_dir/clocks.csv" &
    clocks=$!
    trap 'kill "$clocks" 2>/dev/null || true; rm -rf "$cache"' EXIT
    uv run --no-sync python -m prime_rl.entrypoints.node_agent "$run_dir/configs/latest/resolved/launch.json" \
        --node 0 --hosts localhost
)

qag=--trainer.model.moe.compute.quantized-all-gather
if [[ $mode == --smoke ]]; then
    run_arm "$main" smoke "$qag" --max-steps 2
    exit
elif [[ $mode == --profile-casts ]]; then
    run_arm "$main" main-qag "$qag" --max-steps 5
    run_arm "$main" main-qag-cache "$qag" --trainer.model.cache-quantized-casts --max-steps 5
    run_arm "$pr" pr-qag "$qag" --max-steps 5
    exit
fi

run_arm "$main" main-qag "$qag"
run_arm "$pr" pr-qag "$qag"
run_arm "$main" main-bf16
run_arm "$pr" pr-bf16
run_arm "$main" main-qag-cache "$qag" --trainer.model.cache-quantized-casts
run_arm "$pr" pr-qag-cache "$qag" --trainer.model.cache-quantized-casts
run_arm "$main" main-qag-repeat "$qag"
run_arm "$pr" pr-qag-repeat "$qag"
