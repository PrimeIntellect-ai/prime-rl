"""Compare raw Mini logits before sampling on one B200. Run capture and check in separate processes."""

import argparse
import json
import os
from pathlib import Path

import torch


def _record(model):
    compute = model.compute_logits
    model.captured = []

    def record(*args, **kwargs):
        logits = compute(*args, **kwargs)
        model.captured.append(logits.detach().cpu())
        return logits

    model.compute_logits = record


def _take(model):
    logits, model.captured = model.captured, []
    return logits


def _equal(name, left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise AssertionError(f"{name}: {left.shape} {left.dtype} vs {right.shape} {right.dtype}")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise AssertionError(f"{name}: nonfinite values")
    if not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)):
        raise AssertionError(f"{name}: max absolute difference {(left.float() - right.float()).abs().max().item()}")


def capture(path, output, length):
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(path),
        enforce_eager=True,
        quantization="mxfp8",
        moe_backend="deep_gemm",
        block_size=16,
        dtype="bfloat16",
        hf_overrides={"head_dtype": "float32"},
        max_num_seqs=2,
        max_model_len=4608,
        max_num_batched_tokens=4608,
        gpu_memory_utilization=0.64,
        enable_return_routed_experts=True,
        enable_flashinfer_autotune=False,
        seed=42,
    )
    engine.apply_model(_record)

    def generate(ids, count, prompt_logprobs):
        engine.reset_prefix_cache()
        params = SamplingParams(
            temperature=1,
            top_k=512,
            top_p=0.99,
            logprobs=1,
            prompt_logprobs=prompt_logprobs,
            max_tokens=count,
            ignore_eos=True,
            detokenize=False,
            seed=2,
        )
        sample = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0].outputs[0]
        return sample, engine.apply_model(_take)[0]

    prompt = ([1000, 2001, 523, 221, 448, 52, 780, 510] * 576)[:length]
    decode, steps = generate(prompt, 17, None)
    ids = prompt + list(decode.token_ids[:-1])
    prefill, rows = generate(ids, 1, 1)
    # vLLM computes the last token first, then prompt logprobs, including one padding row.
    logits = torch.cat([torch.cat(rows[1:])[:-1], rows[0]])
    routes = torch.as_tensor(prefill.routed_experts).long()
    if logits.shape != (len(ids), 200058) or routes.shape != (len(ids), 48, 8):
        raise AssertionError((logits.shape, routes.shape))
    _equal("decode logits", logits[-17:], torch.cat(steps))
    _equal("decode routes", routes, torch.as_tensor(decode.routed_experts).long())
    torch.save(dict(ids=torch.tensor(ids), routes=routes, logits=logits), output)
    print(f"Matched all 17 prefill/decode predictions and {len(ids)} route rows")


def _trainer(path):
    import prime_kernels
    from safetensors.torch import load_file

    from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher
    from prime_rl.trainer.models.inkling2.converting_inkling2 import conversion_chain
    from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from prime_rl.trainer.models.layers.expert_compute import MXFP8ExpertCompute

    config = Inkling2LoopTextConfig(**json.loads((path / "config.json").read_text())["text_config"])
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config)
    for name, param in model.named_parameters():
        dtype = torch.float32 if model.keep_in_fp32_for_weight_transfer(name) else torch.bfloat16
        param.data = param.data.to(dtype)
    model.to_empty(device="cuda")
    model.init_buffers_post_meta()
    state = {}
    for shard in sorted(path.glob("model-*.safetensors")):
        state.update(load_file(shard, device="cuda:0"))
    for op in conversion_chain(config, preserve_fp32_queries=True):
        op.hf_to_prime(state)
    model.load_state_dict(state)
    compute = MXFP8ExpertCompute(kernel=prime_kernels.load("mxfp8_moe"), high_precision_wgrad=True)
    for layer in model.model.layers:
        layer.mlp.experts.set_compute(compute)
        layer.mlp.set_token_dispatcher(LocalTokenDispatcher(128, 8, compute.token_group_alignment))
    return model.eval()


@torch.no_grad()
def check(path, fixture, backward):
    from prime_rl.trainer.models.inkling2.exact import exact, head

    data = torch.load(fixture, weights_only=True)
    model = _trainer(path)
    ids = data["ids"].cuda()
    routes = data["routes"].cuda()
    lengths = torch.tensor([len(ids)], device="cuda", dtype=torch.int32)
    chosen = []
    with exact(model.model):
        for layer in model.model.layers:
            layer.mlp.router.register_forward_hook(lambda module, args, output: chosen.append(output[1]))
        for replay in (False, True):
            chosen.clear()
            train = replay and backward
            model.train(train)
            with torch.set_grad_enabled(train):
                hidden = model.model(
                    input_ids=ids[None], seq_lens=lengths, routed_experts=routes[None] if replay else None
                )
                logits = head(model, hidden.last_hidden_state[0])
                _equal("trainer routes", routes, torch.stack(chosen, 1))
                _equal("trainer logits", data["logits"], logits.cpu())
                print(f"Matched {logits.numel()} raw logits and {routes.numel()} expert IDs, replay={replay}")
                if train:
                    torch.nn.functional.cross_entropy(logits[:-1], ids[1:]).backward()
                    grads = [p.grad for p in model.parameters() if p.requires_grad]
                    if any(g is None for g in grads) or not torch.stack([g.isfinite().all() for g in grads]).all():
                        raise AssertionError("Missing or nonfinite gradient")
                    print(f"Finite gradients for {len(grads)} trainable parameters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "check"))
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--backward", action="store_true", help="Check finite gradients on the replay pass")
    args = parser.parse_args()
    if os.environ.get("INKLING2_STRICT") != "1":
        parser.error("Set INKLING2_STRICT=1 before launching either process")
    if not 1 <= args.length <= 4096:
        parser.error("Provide a prompt length between 1 and 4096")
    torch.set_float32_matmul_precision("highest")
    if args.mode == "capture":
        capture(args.model, args.fixture, args.length)
    else:
        check(args.model, args.fixture, args.backward)
