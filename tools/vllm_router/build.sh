#!/usr/bin/env bash
# Build the standalone router with the inline-image patch in a clean checkout.
set -euo pipefail

if [[ $# != 1 || -e $1 ]]; then
    echo "Usage: $0 <new-checkout-directory>" >&2
    exit 2
fi
patch="$(cd "$(dirname "$0")" && pwd)/inline_images.patch"
rev=382d690f4907d59c51d6d4a43b7367284e8d44d7
git clone --branch v0.2.9 --depth 1 https://github.com/PrimeIntellect-ai/router.git "$1"
cd "$1"
test "$(git rev-parse HEAD)" = "$rev"
git apply --check "$patch"
git apply "$patch"
cargo test --locked --lib bidirectional
cargo build --locked --release --bin vllm-router
