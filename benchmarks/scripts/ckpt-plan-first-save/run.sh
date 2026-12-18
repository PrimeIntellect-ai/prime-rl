#!/usr/bin/env bash
set -euo pipefail

out=${1:?usage: run.sh OUTPUT_DIR}
here=$(cd "$(dirname "$0")" && pwd)
configs=tests/integration/configs/reverse-text-sft
sft=(uv run --no-sync sft --deployment.num-train-gpus 2)

"${sft[@]}" @ $configs/start.toml --clean --output-dir "$out/split" --run.name split > "$out/split-start.log" 2>&1
"${sft[@]}" @ $configs/resume.toml --output-dir "$out/split" --run.name split > "$out/split-resume.log" 2>&1
"${sft[@]}" @ $configs/start.toml --max-steps 10 --clean --output-dir "$out/full" --run.name full > "$out/full.log" 2>&1
CKPT_PLAN_PROBE=1 PYTHONPATH="$here/probe" "${sft[@]}" @ $configs/start.toml --clean --output-dir "$out/probe" \
    --run.name probe > "$out/probe.log" 2>&1

for run in split full; do
    echo "== $run"
    sed 's/\x1b\[[0-9;]*m//g' "$out/$run"/*/logs/attempt_*/trainer.log | grep -oE "Step [0-9]+ .*Loss [0-9.]+" | sed 's/|.*|//'
done
echo "== probe"
grep -rh "CKPT_PLAN_PROBE\|Planned checkpoint" "$out/probe" | sed 's/\x1b\[[0-9;]*m//g'
