#!/bin/bash
if [ $# -ne 7 ]; then
    echo "usage: matrix.sh OUT JOBID LAYOUT1_NODES LAYOUT2_NODES BASE_SRC FIX_SRC ROUNDS" >&2
    echo "Runs layout 1 (cp8.toml) on LAYOUT1_NODES and, in parallel, layout 2 (cp1.toml) on LAYOUT2_NODES, each in" >&2
    echo "interleaved rounds (base, fix, fix, base, ...), then writes compare.py's table per layout." >&2
    echo "Environment: as run_arm.sh." >&2
    exit 2
fi
set -euo pipefail
OUT=$(realpath -m "$1") JOBID=$2 L1=$3 L2=$4 BASE_SRC=$5 FIX_SRC=$6 ROUNDS=$7
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

rounds() {
    local layout=$1 nodes=$2 order=(base fix)
    for ((round = 1; round <= ROUNDS; round++)); do
        for arm in "${order[@]}"; do
            local src=$BASE_SRC
            [ "$arm" = fix ] && src=$FIX_SRC
            "$HERE/run_arm.sh" "$OUT/$layout-r$round-$arm" "$JOBID" "$nodes" "$src" "$HERE/$layout.toml"
        done
        order=("${order[1]}" "${order[0]}")
    done
}

rounds cp8 "$L1" > "$OUT/layout1.log" 2>&1 &
L1_PID=$!
rounds cp1 "$L2" > "$OUT/layout2.log" 2>&1 &
L2_PID=$!
L1_CODE=0 L2_CODE=0
wait $L1_PID || L1_CODE=$?
wait $L2_PID || L2_CODE=$?
for layout in cp8 cp1; do
    "$VENV/bin/python" "$HERE/compare.py" "$OUT"/$layout-r1-base "$OUT"/$layout-r*-fix "$OUT"/$layout-r[2-9]-base \
        > "$OUT/compare-$layout.txt" 2>&1 || true
done
exit $((L1_CODE | L2_CODE))
