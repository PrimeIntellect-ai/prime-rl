#!/bin/bash
if [ $# -ne 7 ]; then
    echo "usage: trace.sh OUT TRACES JOBID BASE_NODES FIX_NODES BASE_SRC FIX_SRC" >&2
    echo "Runs layout 1 (cp8.toml) for 8 steps per arm under torch.profiler, every rank traced into" >&2
    echo "TRACES/cp8-trace-<arm>, base on BASE_NODES and fix on FIX_NODES at the same time." >&2
    echo "Environment: as run_arm.sh." >&2
    exit 2
fi
set -euo pipefail
OUT=$(realpath -m "$1") TRACES=$(realpath -m "$2") JOBID=$3 BASE_NODES=$4 FIX_NODES=$5 BASE_SRC=$6 FIX_SRC=$7
HERE=$(cd "$(dirname "$0")" && pwd)

"$HERE/run_arm.sh" "$OUT/cp8-trace-base" "$JOBID" "$BASE_NODES" "$BASE_SRC" "$HERE/cp8.toml" --max-steps 8 \
    --trace-path "$TRACES/cp8-trace-base" &
BASE_PID=$!
"$HERE/run_arm.sh" "$OUT/cp8-trace-fix" "$JOBID" "$FIX_NODES" "$FIX_SRC" "$HERE/cp8.toml" --max-steps 8 \
    --trace-path "$TRACES/cp8-trace-fix" &
FIX_PID=$!
BASE_CODE=0 FIX_CODE=0
wait $BASE_PID || BASE_CODE=$?
wait $FIX_PID || FIX_CODE=$?
exit $((BASE_CODE | FIX_CODE))
