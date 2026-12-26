# Inline images with bidirectional P/D

The router pinned by Prime-RL is archived. This optional patch targets its
v0.2.9 source. It leaves the dependency lock and default launch path unchanged.

On a Linux host with Rust, Python development headers, CMake, Protobuf, pkg-config
and OpenSSL development headers, run `tools/vllm_router/build.sh /tmp/router-inline`
with a new destination. The script checks the exact revision, applies the patch,
runs the focused tests and builds `target/release/vllm-router` in the checkout
(unless `CARGO_TARGET_DIR` is set). Put the tested executable first on the
router worker's PATH. Verify that its help includes the new flag.

Enable `--pd-bidirectional-kv --pd-bidirectional-image-token-id <pad_id>` on a
direct NIXL router. Use the model's unexpanded image token ID, the same
deterministic processor across workers and a session ID per conversation.
Both engines must enable bidirectional transfer. Keep the router TTL below
the decoder block TTL.

The supported request is non-streaming `/inference/v1/generate` with
`return_token_ids=true`, one placeholder token per inline image, and
`content_parts` containing only `{"type":"image_url","url":"data:image/png;base64,..."}`
(PNG, JPEG and WebP). Every turn still sends all images. The router checks
ordered image data and positions in addition to the logical token prefix,
and validates expansion against the workers' metadata before retaining a
handle. Unsupported media or missing layout evidence skips reverse reuse.
No changes are needed for existing text-only workloads.

## Mixed chat and token traffic

Prime-RL's online evals send chat completions. A chat request still uses the
normal prefill-to-decode transfer, but the router cannot prove that the next
rendered chat prompt extends the same token prefix. When the image flag is
enabled, the router marks these requests and other ineligible turns with
`prime_rl_skip_reverse_kv` in the decode connector parameters. Pair this
build with the Prime-RL NIXL change in #5375. A worker that ignores the flag
can retain blocks that nobody will read until the entire decode TTL elapses.
Check prefill's external hits and NIXL bytes separately from decode's counters.

## Recurrent turn-start state

When decode returns a saved turn-start state, its coverage can end one
text token before the expanded prompt ends. The router subtracts the
uncovered text suffix from the logical prefix length and checks the
ordered image digest and token prefix. The original expanded coverage
and all block IDs are passed to prefill unchanged. A cut through an
image is rejected. The router sends the trailing text count in
`prime_rl_image_text_tail` so paired workers can avoid leasing copies
that the router cannot use.
