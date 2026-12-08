#!/bin/bash
if [ $# -lt 5 ]; then
    echo "usage: run_arm.sh RUN_DIR JOBID NODELIST SRC LAYOUT_TOML [sft overrides...]" >&2
    echo "Runs the SFT trainer on base.toml plus LAYOUT_TOML on every node of NODELIST inside Slurm job JOBID, with the" >&2
    echo "code of SRC (a git archive of the arm's commit) first on PYTHONPATH, NCCL_DEBUG=INFO logs per process and" >&2
    echo "fresh node-local compile caches." >&2
    echo "Environment: VENV (virtual env to run, required), PORT (rendezvous port), SRUN_TIME (srun -t, minutes)," >&2
    echo "SHARED_CACHE (node-local compile cache directory kept across runs instead of a fresh one)." >&2
    exit 2
fi
set -euo pipefail
RUN_DIR=$(realpath -m "$1") JOBID=$2 NODELIST=$3 SRC=$(realpath "$4") LAYOUT=$(realpath "$5")
shift 5
OVERRIDES=("$@")

HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$RUN_DIR" ]; then
    echo "$RUN_DIR exists" >&2
    exit 1
fi
HOSTS=($(scontrol show hostnames "$NODELIST"))
NNODES=${#HOSTS[@]}
HEAD=${HOSTS[0]}
PORT=${PORT:-$((20000 + RANDOM % 20000))}
NAME=$(basename "$RUN_DIR")
SRUN=(srun --jobid="$JOBID" --overlap ${SRUN_TIME:+-t "$SRUN_TIME"})
export PYTHONPATH=$SRC/src:$SRC/packages/prime-rl-configs/src HF_HUB_OFFLINE=1

mkdir -p "$RUN_DIR"
printf '%q ' "$0" "$RUN_DIR" "$JOBID" "$NODELIST" "$SRC" "$LAYOUT" "${OVERRIDES[@]}" > "$RUN_DIR/command.txt"
echo >> "$RUN_DIR/command.txt"
echo "${HOSTS[*]}" > "$RUN_DIR/nodes.txt"
cp "$HERE/base.toml" "$LAYOUT" "$RUN_DIR/"

(cd "$RUN_DIR" && "$VENV/bin/sft" @ "$HERE/base.toml" @ "$LAYOUT" "${OVERRIDES[@]}" --slurm --dry-run --no-dashboard \
    --output-dir "$RUN_DIR" --run.name run) > "$RUN_DIR/resolve.log" 2>&1
CONFIG=$(find "$RUN_DIR/run/configs" -name trainer.json | sort | tail -n1)
test -f "$CONFIG"
"$VENV/bin/python" "$HERE/trainer_env.py" "$CONFIG" > "$RUN_DIR/env.sh"

export RUN_DIR CONFIG NNODES HEAD PORT NAME VENV TORCH_LOGS=recompiles SHARED_CACHE=${SHARED_CACHE:-}
export PRL_ATTEMPT_CONFIG_DIR=$(dirname "$CONFIG") PRL_ATTEMPT_LOG_DIR=$RUN_DIR/run/logs
mkdir -p "$RUN_DIR/run/logs/trainer" "$RUN_DIR/clocks" "$RUN_DIR/nccl"
echo "$NAME: ${HOSTS[*]} (rendezvous $HEAD:$PORT)"

"${SRUN[@]}" -N "$NNODES" --ntasks-per-node=1 -w "$NODELIST" --kill-on-bad-exit=1 bash -c '
    set -o pipefail
    ulimit -n 65536
    source $RUN_DIR/env.sh
    if [ -n "$SHARED_CACHE" ]; then
        CACHE=$SHARED_CACHE
    else
        CACHE=/tmp/$USER/ep-duplicate-communicator/$NAME
        rm -rf $CACHE
    fi
    export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor DG_JIT_CACHE_DIR=$CACHE/deep_gemm
    export CUTE_DSL_CACHE_DIR=$CACHE/cutlass_python_cache QUACK_CACHE_DIR=$CACHE/quack TILELANG_CACHE_DIR=$CACHE/tilelang
    export NCCL_DEBUG=INFO NCCL_DEBUG_FILE=$RUN_DIR/nccl/node_$SLURM_PROCID.%p.log
    IB_HCA=$(ibv_devinfo 2>/dev/null | sed -n -e "/hca_id/p" -e "/link_layer:/p" | grep -B1 InfiniBand | grep hca_id \
        | sed -e "s/^hca_id://g" | tr -d "[[:blank:]]" | paste -sd,)
    [ -n "$IB_HCA" ] && export NCCL_IB_HCA=$IB_HCA
    $VENV/bin/python -c "import prime_rl.configs, prime_rl.trainer.parallel_dims as p; print(p.__file__, prime_rl.configs.__file__)" \
        > $RUN_DIR/prime_rl_file_node_$SLURM_PROCID.txt
    env | grep "^NCCL_" | sort > $RUN_DIR/nccl_env_node_$SLURM_PROCID.txt
    nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active \
        --format=csv -lms 100 > $RUN_DIR/clocks/node_$SLURM_PROCID.csv &
    CLOCKS=$!
    $VENV/bin/torchrun --nnodes=$NNODES --nproc-per-node=8 --rdzv-backend=c10d \
        --rdzv-endpoint=$HEAD:$PORT --rdzv-id=$NAME \
        --log-dir=$RUN_DIR/run/logs/trainer/torchrun --tee=3 --redirects=3 --local-ranks-filter=0 \
        -m prime_rl.trainer.sft.train @ $CONFIG 2>&1 | sed -u "s/^\[[a-zA-Z]*[0-9]*\]://" \
        > $RUN_DIR/run/logs/trainer/node_$SLURM_PROCID.log
    CODE=$?
    kill $CLOCKS
    exit $CODE
'
