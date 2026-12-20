"""Capture all vocabulary logits from incremental generation and independent prefills."""

import os
from pathlib import Path

import torch
from cases import CASES, SINGLES, code_tokens, tokens
from vllm import LLM, SamplingParams


def install(model, llm):
    import ds4_attn
    import ds4_index
    import ds4_projection
    import ds4_rope
    import experts
    import mhc
    import numerics
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import RoutedExpertsCapturer

    model.logits_processor.head_dtype = torch.float32
    router = RoutedExpertsCapturer(8192, llm.llm_engine.vllm_config)
    numerics.install_vllm()
    ds4_index.install()
    mhc.install(model)
    ds4_projection.install()
    ds4_attn.install()
    ds4_rope.install(model, length=8192)
    experts.install(model, router)
    return router


def capture(model, llm, router, case, rank, root):
    n = case.length
    distractors = [tokens(13 * i) for i in range(1, case.batch)]
    prompt = tokens(n) if case.prompt == "random" else code_tokens(os.environ["WEIGHTS"], n)
    samples, routes = [], []
    original = model.compute_logits

    def logits(*args, **kwargs):
        y = original(*args, **kwargs)
        if rank == 0:
            # The target is last. All ranks use identical, unchunked batches.
            assert y.shape == (case.batch, 129280)
            i = len(samples)
            decode = 0 < i <= case.steps
            length = 1 if decode else n + max(0, i - case.steps)
            offset = len(distractors) if decode else sum(map(len, distractors))
            routes.append(router.device_buffer[offset : offset + length].clone())
            samples.append(y[-1].detach().clone())
        return y

    def generate(count):
        inputs = [{"prompt_token_ids": seq} for seq in [*distractors, prompt]]
        params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True, detokenize=False)
        return llm.generate(inputs, params, use_tqdm=False)[-1].outputs[0].token_ids

    model.compute_logits = logits
    try:
        generated = generate(case.steps + 1)
        assert len(generated) == case.steps + 1
        for token in generated[:-1]:
            prompt = prompt + [int(token)]
            generate(1)
    finally:
        model.compute_logits = original
    if rank != 0:
        return

    assert len(samples) == 2 * case.steps + 1
    assert [int(row.argmax()) for row in samples[: case.steps + 1]] == list(generated)
    ids = torch.cat(routes[: case.steps + 1], dim=0)
    assert ids.shape == (len(prompt), 43, 6)
    assert ((0 <= ids) & (ids < 256)).all() and (ids.sort(-1).values.diff(dim=-1) > 0).all()
    assert torch.equal(ids, routes[-1]), f"{case.name} expert IDs differ"
    # Publish only complete captures to the independent trainer processes.
    tmp = root / f"{case.name}.tmp"
    torch.save((prompt, ids.cpu(), torch.stack(samples).cpu()), tmp)
    tmp.replace(root / f"{case.name}.pt")


def main():
    rank = int(os.environ["VLLM_DP_RANK"])
    torch.set_float32_matmul_precision("highest")
    llm = LLM(
        distributed_executor_backend="uni",
        model=os.environ["WEIGHTS"],
        dtype="bfloat16",
        enforce_eager=True,
        hf_overrides={"head_dtype": "float32", "moe_router_dtype": "float32"},
        max_model_len=8192,
        max_num_seqs=8,
        max_num_batched_tokens=8192,
        quantization="mxfp8",
        quantization_config={"ignore": ["*.wo_a", "*.indexer.*"]},
        kv_cache_dtype="fp8",
        block_size=256,
        attention_config={"indexer_kv_dtype": "fp8"},
        kernel_config={"enable_flashinfer_autotune": False},
        enable_prefix_caching=False,
        enable_expert_parallel=True,
        all2all_backend="flashinfer_nvlink_one_sided",
        moe_backend="flashinfer_trtllm",
        gpu_memory_utilization=0.74,
        safetensors_load_strategy="prefetch",
        skip_tokenizer_init=True,
        seed=123,
    )
    model = llm.apply_model(lambda m: m)[0]
    router = install(model, llm)
    for case in CASES + SINGLES:
        capture(model, llm, router, case, rank, Path(os.environ["CAPTURES"]))


if __name__ == "__main__":
    main()
