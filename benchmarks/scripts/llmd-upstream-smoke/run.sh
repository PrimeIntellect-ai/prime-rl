#!/usr/bin/env bash
set -euo pipefail

out=${1:?usage: run.sh OUTPUT_DIR}
here=$(cd "$(dirname "$0")" && pwd)
bin=third_party/llmd/bin
mkdir -p "$out"

test "$(git -C third_party/llmd/src rev-parse HEAD)" = 363ce3a3ab310980a526553fc4fcf968d7e04321
"$bin/epp" --help > "$out/epp.help" 2>&1
"$bin/pd-sidecar" --help > "$out/pd-sidecar.help" 2>&1
for flag in pool-name pool-namespace config-file grpc-port grpc-health-port metrics-port secure-serving \
    metrics-endpoint-auth tracing; do
    grep -qE -- "(^|[[:space:]])--$flag([=[:space:]]|$)" "$out/epp.help" || { echo "epp lacks --$flag"; exit 1; }
done
for flag in port vllm-port kv-connector secure-proxy enable-ssrf-protection inference-pool data-parallel-size; do
    grep -qE -- "(^|[[:space:]])--$flag([=[:space:]]|$)" "$out/pd-sidecar.help" || { echo "pd-sidecar lacks --$flag"; exit 1; }
done
echo "every launch flag is present"

uv run --no-sync python "$here/check_epp_configs.py" "$out/epp-configs"

uv run --no-sync inference @ "$here/smoke.toml" --output-dir "$out/inference" > "$out/inference.log" 2>&1 &
inference=$!
trap 'kill -TERM "$inference" 2>/dev/null; wait "$inference" || true' EXIT
for _ in $(seq 300); do
    curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
    kill -0 "$inference" || { echo "inference exited, see $out/inference.log"; exit 1; }
    sleep 2
done
for route in v1/chat/completions:chat inference/v1/generate:generate; do
    echo "== /${route%%:*}"
    curl -sS -w '\nHTTP %{http_code}\n' -H 'Content-Type: application/json' \
        -d @"$here/${route##*:}.json" "http://127.0.0.1:8000/${route%%:*}" | tee "$out/${route##*:}.out"
    tail -1 "$out/${route##*:}.out" | grep -q 'HTTP 200'
done
