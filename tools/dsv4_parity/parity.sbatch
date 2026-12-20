#!/bin/bash
#SBATCH --job-name=dsv4-parity
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
: "${WEIGHTS:?Set WEIGHTS to the shared BF16 checkpoint directory}"
: "${MEGA_PATH:?Set MEGA_PATH to the Prime MegaMoE build containing deep_gemm}"
test -f "$WEIGHTS/model.safetensors.index.json"
test -d "$MEGA_PATH/deep_gemm"
export TOOL="$PWD/tools/dsv4_parity"
export CAPTURES="${CAPTURES:-$PWD/outputs/dsv4-parity-$SLURM_JOB_ID}"
mkdir -p "$(dirname "$CAPTURES")"
mkdir "$CAPTURES"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONOPTIMIZE
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${hosts[0]}" MASTER_PORT=32667
trainer_hosts=$(IFS=,; echo "${hosts[*]:0:4}")

# Keep vLLM's DeepGEMM on the inference import path until the model is loaded.
srun -N1 -n1 -w "${hosts[4]}" --gpus-per-node=8 --kill-on-bad-exit=1 bash -euc '
    export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DP_SIZE=8 VLLM_DP_MASTER_IP=127.0.0.1 VLLM_DP_MASTER_PORT=31961
    export VLLM_FLOAT32_MATMUL_PRECISION=highest PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
    pids=()
    for rank in {0..7}; do
        VLLM_DP_RANK=$rank uv run --no-sync python "$TOOL/inference.py" >"$CAPTURES/vllm-$rank.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
' &
inference=$!

srun -N4 -n4 -w "$trainer_hosts" --ntasks-per-node=1 --gpus-per-node=8 --kill-on-bad-exit=1 bash -euc '
    export PYTHONPATH="$MEGA_PATH:${PYTHONPATH:-}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    exec uv run --no-sync torchrun --nnodes=4 --nproc-per-node=8 --node-rank="$SLURM_PROCID" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" "$TOOL/trainer.py" \
        >"$CAPTURES/trainer-$SLURM_PROCID.log" 2>&1
' &
trainer=$!
wait -n -p first "$trainer" "$inference"
if [[ $first == "$inference" ]]; then
    wait "$trainer"
else
    wait "$inference"
fi
uv run --no-sync python "$TOOL/check.py" "$CAPTURES"
