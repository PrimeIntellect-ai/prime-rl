#!/usr/bin/env bash
# On a GPU node: the Muon tests on both arms (GPU cases included), the bitwise fused AdamW test on the branch, and
# dtype_check.py on both arms. Logs land in $OUT.
#
#   tests.sh BASE_DIR BRANCH_DIR
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=${OUT:?set OUT to the directory the logs land in}
mkdir -p "$out"
for arm in base branch; do
    dir=$1
    [ "$arm" = branch ] && dir=$2
    (
        cd "$dir"
        tests=(tests/unit/train/test_muon.py)
        [ "$arm" = branch ] && tests+=(tests/unit/train/test_muon_fused_adamw.py)
        uv run --no-sync pytest -v -p no:cacheprovider "${tests[@]}" > "$out/pytest-$arm.log" 2>&1
        echo "$arm pytest exit $?" | tee -a "$out/summary.txt"
        uv run --no-sync python "$here/dtype_check.py" > "$out/dtype-$arm.log" 2>&1
        echo "$arm dtype_check: $(tail -1 "$out/dtype-$arm.log")" | tee -a "$out/summary.txt"
    )
done
