import pytest
import torch
import torch.nn.functional as F

from prime_rl.trainer.models.layers import lm_head as lm_head_module
from prime_rl.trainer.models.layers.lm_head import IGNORE_INDEX, FusedOutputLinear, LossGroups, VanillaOutputLinear

B, S, H, V = 2, 7, 8, 37
UPSTREAM = 0.25  # stands in for the 1 / grad_accum_steps scaling in the SFT loop

HEADS = {
    "fused": lambda chunk_size: FusedOutputLinear(H, V, chunk_size=chunk_size),
    "vanilla": lambda chunk_size: VanillaOutputLinear(H, V),
}


def _reference_and_grads(hidden, weight, target_ids, loss_mask):
    hidden = hidden.detach().clone().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    logits = hidden @ weight.t()
    loss = F.cross_entropy(logits.view(-1, V), target_ids.view(-1), reduction="none")[loss_mask.view(-1)].sum()
    (loss * UPSTREAM).backward()
    return loss.detach(), hidden.grad, weight.grad


def _inputs():
    torch.manual_seed(0)
    hidden = torch.randn(B, S, H)
    weight = torch.randn(V, H)
    target_ids = torch.randint(0, V, (B, S))
    loss_mask = torch.rand(B, S) > 0.3
    return hidden, weight, target_ids, loss_mask


@pytest.mark.parametrize("head", list(HEADS))
@pytest.mark.parametrize("chunk_size", [1, 5, 64])
@pytest.mark.parametrize("scored_only", [False, True])
def test_lm_head_labels_without_temperature_returns_summed_cross_entropy(head, chunk_size, scored_only):
    hidden, weight, target_ids, loss_mask = _inputs()
    reference, ref_hidden_grad, ref_weight_grad = _reference_and_grads(hidden, weight, target_ids, loss_mask)

    lm_head = HEADS[head](chunk_size)
    lm_head.weight = torch.nn.Parameter(weight.clone())
    hidden = hidden.clone().requires_grad_(True)
    num_labels = int(loss_mask.sum()) if scored_only else None
    out = lm_head(hidden, target_ids.masked_fill(~loss_mask, IGNORE_INDEX), num_labels=num_labels)
    assert set(out) == {"loss"}
    (out["loss"] * UPSTREAM).backward()

    torch.testing.assert_close(out["loss"], reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden_grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.weight.grad, ref_weight_grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("head", list(HEADS))
@pytest.mark.parametrize("chunk_size", [1, 5, 64])
@pytest.mark.parametrize("scored_only", [False, True])
def test_lm_head_loss_groups_sum_per_group_and_weight_the_loss(head, chunk_size, scored_only):
    hidden, weight, target_ids, loss_mask = _inputs()
    group_ids = torch.randint(0, 3, (B, S))
    label_weights = torch.rand(B, S) + 0.5

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    token_ce = F.cross_entropy((ref_hidden @ ref_weight.t()).view(-1, V), target_ids.view(-1), reduction="none")
    token_ce = token_ce * loss_mask.view(-1)
    reference = (token_ce * label_weights.view(-1)).sum()
    (reference * UPSTREAM).backward()
    ref_groups = torch.zeros(3).index_add_(0, group_ids.view(-1), token_ce.detach())

    lm_head = HEADS[head](chunk_size)
    lm_head.weight = torch.nn.Parameter(weight.clone())
    hidden = hidden.clone().requires_grad_(True)
    out = lm_head(
        hidden,
        target_ids.masked_fill(~loss_mask, IGNORE_INDEX),
        num_labels=int(loss_mask.sum()) if scored_only else None,
        loss_groups=LossGroups(group_ids, 3, label_weights),
    )
    (out["loss"] * UPSTREAM).backward()

    torch.testing.assert_close(out["loss"], reference.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out["group_loss"], ref_groups, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.weight.grad, ref_weight.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunk_size", [1, 5, 64])
def test_fused_lm_head_with_temperature_keeps_logprob_path(chunk_size):
    hidden, weight, target_ids, loss_mask = _inputs()
    reference, ref_hidden_grad, ref_weight_grad = _reference_and_grads(hidden, weight, target_ids, loss_mask)

    lm_head = FusedOutputLinear(H, V, chunk_size=chunk_size)
    lm_head.weight = torch.nn.Parameter(weight.clone())
    hidden = hidden.clone().requires_grad_(True)
    out = lm_head(hidden, target_ids, temperature=torch.ones(B, S))
    assert set(out) == {"logprobs", "entropy", "support_logprobs"}
    assert out["support_logprobs"] is None
    loss = -out["logprobs"][loss_mask].sum()
    (loss * UPSTREAM).backward()

    torch.testing.assert_close(loss, reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hidden.grad, ref_hidden_grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm_head.weight.grad, ref_weight_grad, rtol=1e-5, atol=1e-5)


requires_quack_cross_entropy = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in lm_head_module._QUACK_CROSS_ENTROPY_CAPABILITIES,
    reason="quack's cross-entropy kernel does not support this GPU",
)


@pytest.mark.gpu
@pytest.mark.tiny
@requires_quack_cross_entropy
@pytest.mark.parametrize("vocab", [37, 32002, 151936, 201088])
@pytest.mark.parametrize("with_grad", [True, False])
def test_cross_entropy_kernel_matches_eager_math(monkeypatch, vocab, with_grad):
    """quack's fused kernel gives the per-token loss and logits gradient of the eager math (the path on CPUs and on
    GPUs quack does not support), zero on masked tokens."""
    torch.manual_seed(0)
    logits = torch.randn(300, vocab, device="cuda") * 3
    labels = torch.randint(0, vocab, (300,), device="cuda")
    labels[::3] = IGNORE_INDEX

    def run():
        loss = torch.empty(300, device="cuda")
        grad_logits = lm_head_module._cross_entropy(logits.clone(), labels, loss, with_grad=with_grad)
        return loss, grad_logits

    fused_loss, fused_grad = run()
    monkeypatch.setattr(lm_head_module, "_quack_cross_entropy_supported", lambda *args: False)
    eager_loss, eager_grad = run()
    torch.testing.assert_close(fused_loss, eager_loss)
    if with_grad:
        torch.testing.assert_close(fused_grad, eager_grad)
    else:
        assert fused_grad is None and eager_grad is None


@pytest.mark.gpu
@pytest.mark.tiny
@requires_quack_cross_entropy
@pytest.mark.parametrize("vocab, hidden", [(37, 8), (32002, 100), (201088, 256)])
@pytest.mark.parametrize("chunk_size", [96, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("softcap", [None, 20.0])
def test_fused_lm_head_cross_entropy_kernel_matches_eager_math(monkeypatch, vocab, hidden, chunk_size, dtype, softcap):
    """With quack's kernel the chunked head gives the eager math's loss, with and without gradients, and hidden and
    weight gradients."""
    torch.manual_seed(0)
    hidden_states = torch.randn(1, 300, hidden, device="cuda", dtype=dtype)
    labels = torch.randint(0, vocab, (1, 300), device="cuda")
    labels[torch.rand(1, 300, device="cuda") < 0.3] = IGNORE_INDEX
    labels[:, :100] = IGNORE_INDEX
    with torch.device("cuda"):
        lm_head = FusedOutputLinear(hidden, vocab, chunk_size=chunk_size, softcap=softcap)
    lm_head.weight = torch.nn.Parameter(torch.randn(vocab, hidden, device="cuda", dtype=dtype) * 3 / hidden**0.5)

    def run():
        lm_head.weight.grad = None
        inputs = hidden_states.clone().requires_grad_(True)
        loss = lm_head(inputs, labels)["loss"]
        (loss * UPSTREAM).backward()
        with torch.no_grad():
            eval_loss = lm_head(hidden_states, labels)["loss"]
        return loss.detach(), eval_loss, inputs.grad, lm_head.weight.grad

    fused = run()
    monkeypatch.setattr(lm_head_module, "_quack_cross_entropy_supported", lambda *args: False)
    eager = run()
    torch.testing.assert_close(fused[:2], eager[:2])
    # In bf16 the weight gradient adds up chunk by chunk in bf16, where one rounding difference can grow to a few ulps
    grad_tolerance = {"atol": 1e-4, "rtol": 1.6e-2} if dtype == torch.bfloat16 else {}
    torch.testing.assert_close(fused[2:], eager[2:], **grad_tolerance)
