#!/usr/bin/env bash
# The timing matrix on one node, serially: ROUNDS rounds (default 3), each a cold and a warm run of both arms, in
# ABBA order within a round (cold base, cold branch, warm branch, warm base) and mirrored in the next
# round. A warm run reuses the compile caches its arm's cold run filled in the same round.
#
#   rounds.sh BASE_DIR BRANCH_DIR
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
declare -A arms=([base]=$1 [branch]=$2)
for round in $(seq 1 "${ROUNDS:-3}"); do
    if (( round % 2 )); then order=(base branch); else order=(branch base); fi
    for arm in "${order[@]}"; do
        "$here/run.sh" "${arms[$arm]}" "r$round-$arm-cold" "r$round-$arm" cold
    done
    for arm in "${order[1]}" "${order[0]}"; do
        "$here/run.sh" "${arms[$arm]}" "r$round-$arm-warm" "r$round-$arm" warm
    done
done
