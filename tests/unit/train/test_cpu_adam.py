import threading

import torch

from prime_rl.trainer.optim.cpu_adam import (
    adamw_step,
    add_bfloat16_,
    copy_bfloat16_,
    copy_or_add_bfloat16_multi_,
    muon_accumulate_multi_,
    muon_apply_,
    muon_update_input_,
    set_num_threads,
    sign_sgd_step,
    squared_norm,
)
from prime_rl.trainer.optim.offload import _cast_full_offload_compute_parameters
from prime_rl.trainer.optim.sign_sgd import SignSGD


def test_full_offload_preserves_per_parameter_compute_dtypes():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False))
    bfloat16_param, float32_param = model.parameters()
    float32_param.data.fill_(1.0001)
    original_float32 = float32_param.detach().clone()
    model.register_buffer("statistics", torch.tensor([1.0001], dtype=torch.float32))
    original_statistics = model.statistics.detach().clone()
    policy = {
        id(bfloat16_param): (torch.bfloat16, torch.bfloat16),
        id(float32_param): (torch.float32, torch.float32),
    }

    _cast_full_offload_compute_parameters(model, policy)

    assert bfloat16_param.dtype == torch.bfloat16
    assert float32_param.dtype == torch.float32
    torch.testing.assert_close(float32_param, original_float32, rtol=0, atol=0)
    torch.testing.assert_close(model.statistics, original_statistics, rtol=0, atol=0)


def test_native_cpu_adamw_matches_fused_torch_and_preserves_gradients():
    torch.manual_seed(0)
    accumulated = torch.randn(1025)
    contribution = torch.randn(1025).bfloat16()
    expected_accumulation = accumulated + contribution.float()
    add_bfloat16_(accumulated, contribution)
    torch.testing.assert_close(accumulated, expected_accumulation, rtol=0, atol=0)
    copy_bfloat16_(accumulated, contribution)
    torch.testing.assert_close(accumulated, contribution.float(), rtol=0, atol=0)
    destinations = [torch.randn(1025), torch.randn(513)]
    sources = [torch.randn(1025).bfloat16(), torch.randn(513).bfloat16()]
    expected = [destinations[0] + sources[0].float(), sources[1].float()]
    copy_or_add_bfloat16_multi_(destinations, sources, [True, False])
    for actual, expected_tensor in zip(destinations, expected):
        torch.testing.assert_close(actual, expected_tensor, rtol=0, atol=0)

    shapes = [(29,), (33, 65), (257, 129)]
    initial = [torch.randn(shape) for shape in shapes]
    native_params = [tensor.clone() for tensor in initial]
    float_gradient_params = [tensor.clone() for tensor in initial]
    torch_params = [torch.nn.Parameter(tensor.clone()) for tensor in initial]
    exp_avgs = [torch.zeros_like(tensor) for tensor in native_params]
    exp_avg_sqs = [torch.zeros_like(tensor) for tensor in native_params]
    state_steps = [torch.zeros((), dtype=torch.float32) for _ in native_params]
    float_gradient_exp_avgs = [torch.zeros_like(tensor) for tensor in native_params]
    float_gradient_exp_avg_sqs = [torch.zeros_like(tensor) for tensor in native_params]
    float_gradient_state_steps = [torch.zeros((), dtype=torch.float32) for _ in native_params]
    float_compute_params = [torch.empty_like(tensor) for tensor in native_params]
    compute_dtypes = [torch.bfloat16, torch.float32, torch.bfloat16]
    compute_params = [torch.empty_like(tensor, dtype=dtype) for tensor, dtype in zip(native_params, compute_dtypes)]
    torch_optimizer = torch.optim.AdamW(
        torch_params,
        lr=3e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        fused=True,
    )

    for iteration in range(1, 6):
        gradient_scale = 1.0 / (iteration * 7 + 3)
        gradients = [torch.randn_like(tensor).bfloat16() for tensor in native_params]
        native_gradients = [gradient.clone() for gradient in gradients]
        for param, gradient in zip(torch_params, gradients):
            param.grad = gradient.float()
        torch_optimizer.grad_scale = torch.tensor(1.0 / gradient_scale)
        torch_optimizer.found_inf = torch.zeros((), dtype=torch.float32)
        torch_optimizer.step()

        adamw_step(
            float_gradient_params,
            [gradient.float() for gradient in gradients],
            float_gradient_exp_avgs,
            float_gradient_exp_avg_sqs,
            float_gradient_state_steps,
            float_compute_params,
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            weight_decay=0.1,
            eps=1e-8,
            gradient_scale=gradient_scale,
        )
        adamw_step(
            native_params,
            native_gradients,
            exp_avgs,
            exp_avg_sqs,
            state_steps,
            compute_params,
            lr=3e-4,
            beta1=0.9,
            beta2=0.95,
            weight_decay=0.1,
            eps=1e-8,
            gradient_scale=gradient_scale,
        )

        for actual, expected in zip(native_gradients, gradients):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for compute_param, native_param in zip(compute_params, native_params):
            torch.testing.assert_close(compute_param, native_param.to(compute_param.dtype), rtol=0, atol=0)
        for compute_param, native_param in zip(float_compute_params, float_gradient_params):
            torch.testing.assert_close(compute_param, native_param, rtol=0, atol=0)

    for actual, expected in zip(native_params, float_gradient_params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(exp_avgs, float_gradient_exp_avgs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(exp_avg_sqs, float_gradient_exp_avg_sqs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(state_steps, float_gradient_state_steps):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    for native_param, torch_param in zip(native_params, torch_params):
        torch.testing.assert_close(native_param, torch_param, rtol=1e-6, atol=1e-7)
    for index, torch_param in enumerate(torch_params):
        state = torch_optimizer.state[torch_param]
        torch.testing.assert_close(exp_avgs[index], state["exp_avg"], rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(exp_avg_sqs[index], state["exp_avg_sq"], rtol=1e-6, atol=1e-8)
        assert state_steps[index].item() == state["step"].item() == 5


def test_native_cpu_adamw_does_not_depend_on_the_thread_count():
    torch.manual_seed(0)
    shapes = [(100_003,), (1025, 67)]
    initial = [torch.randn(shape) for shape in shapes]
    gradients = [torch.randn(shape).bfloat16() for shape in shapes]
    default_threads = torch.get_num_threads()
    results = []
    try:
        for threads in (1, 2, 3, 5, 6):
            torch.set_num_threads(threads)
            params = [tensor.clone() for tensor in initial]
            exp_avgs = [torch.full(shape, 1e-3) for shape in shapes]
            exp_avg_sqs = [torch.full(shape, 1e-6) for shape in shapes]
            compute_params = [torch.empty(shape, dtype=torch.bfloat16) for shape in shapes]
            adamw_step(
                params,
                gradients,
                exp_avgs,
                exp_avg_sqs,
                [torch.tensor(3.0) for _ in shapes],
                compute_params,
                lr=3e-4,
                beta1=0.9,
                beta2=0.95,
                weight_decay=0.1,
                eps=1e-8,
                gradient_scale=0.37,
            )
            results.append(params + exp_avgs + exp_avg_sqs + compute_params)
    finally:
        torch.set_num_threads(default_threads)
    for result in results[1:]:
        for actual, expected in zip(result, results[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_set_num_threads_outlives_a_lower_process_default():
    default_threads = torch.get_num_threads()
    threads_set, lowered = threading.Event(), threading.Event()
    seen = []

    def worker():
        try:
            set_num_threads(4)
        finally:
            threads_set.set()
        lowered.wait()
        add_bfloat16_(torch.zeros(8), torch.zeros(8, dtype=torch.bfloat16))
        seen.append(torch.get_num_threads())

    thread = threading.Thread(target=worker)
    thread.start()
    threads_set.wait()
    try:
        torch.set_num_threads(1)  # what torch's DataLoader pin-memory thread does
        lowered.set()
        thread.join()
    finally:
        torch.set_num_threads(default_threads)
    assert seen == [4]


def test_native_cpu_sign_sgd_matches_python_reference():
    torch.manual_seed(0)
    # Sizes deliberately off vector-width multiples to exercise the scalar tail.
    shapes = [(17,), (33, 65), (257, 129), (1000,)]
    gradient_dtypes = [torch.bfloat16, torch.float32, torch.bfloat16, torch.float32]
    compute_dtypes = [torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16]
    for weight_decay in (0.0, 0.1):
        initial = [torch.randn(shape) for shape in shapes]
        native_params = [tensor.clone() for tensor in initial]
        reference_params = [torch.nn.Parameter(tensor.clone()) for tensor in initial]
        compute_params = [torch.empty_like(tensor, dtype=dtype) for tensor, dtype in zip(native_params, compute_dtypes)]
        reference = SignSGD(reference_params, lr=3e-4, weight_decay=weight_decay)
        for iteration in range(1, 6):
            gradient_scale = 1.0 / (iteration * 7 + 3)
            gradients = []
            for tensor, dtype in zip(native_params, gradient_dtypes):
                gradient = torch.randn_like(tensor).to(dtype)
                gradient.view(-1)[::7] = 0.0  # exercise sign(0) == 0
                gradients.append(gradient)
            # The reference sees scaled FP32 gradients; the native kernel consumes the raw
            # unscaled gradients because sign(scale * g) == sign(g) for scale > 0.
            for param, gradient in zip(reference_params, gradients):
                param.grad = gradient.float() * gradient_scale
            reference.step()
            native_gradients = [gradient.clone() for gradient in gradients]
            sign_sgd_step(
                native_params,
                native_gradients,
                compute_params,
                lr=3e-4,
                weight_decay=weight_decay,
            )
            for actual, expected in zip(native_gradients, gradients):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for native_param, reference_param in zip(native_params, reference_params):
                torch.testing.assert_close(native_param, reference_param, rtol=0, atol=0)
            for compute_param, native_param in zip(compute_params, native_params):
                torch.testing.assert_close(compute_param, native_param.to(compute_param.dtype), rtol=0, atol=0)


def test_native_cpu_muon_kernels_match_python_reference():
    torch.manual_seed(0)
    # Sizes deliberately off vector-width multiples to exercise the partial last block.
    shapes = [(17,), (33, 65), (257, 129)]
    gradient_dtypes = [torch.bfloat16, torch.float32, torch.bfloat16]
    mus = [0.95, 0.9, 0.95]
    for update_momentum, defer in ((True, False), (True, True), (False, False)):
        momentums = [torch.randn(shape) for shape in shapes]
        expected_momentums = [momentum.clone() for momentum in momentums]
        sums = [torch.empty(shape, dtype=torch.bfloat16) for shape in shapes]
        expected_sums = [torch.zeros(shape) for shape in shapes]
        squared_norms = torch.zeros(len(shapes), dtype=torch.float64)
        for micro_step in range(3):
            grads = [torch.randn(shape).to(dtype) for shape, dtype in zip(shapes, gradient_dtypes)]
            originals = [grad.clone() for grad in grads]
            # The last accumulation also writes the Newton-Schulz inputs over the BF16 gradients.
            write = update_momentum and micro_step == 2
            muon_accumulate_multi_(
                momentums,
                sums,
                grads,
                [micro_step == 0] * len(shapes),
                mus,
                gradient_scale=0.37,
                update_momentum=update_momentum and (not defer or micro_step == 2),
                momentum_from_sum=defer and micro_step == 2,
                squared_norms=squared_norms if micro_step == 2 else None,
                write_updates=[dtype == torch.bfloat16 for dtype in gradient_dtypes] if write else None,
                nesterov=[True, False, True] if write else None,
            )
            for index, (grad, mu) in enumerate(zip(originals, mus)):
                previous = expected_sums[index].float() if micro_step else torch.zeros(shapes[index])
                expected_sums[index] = (previous + grad.float()).bfloat16()
                if defer:
                    if micro_step == 2:
                        expected_momentums[index] = expected_momentums[index] * mu + expected_sums[index].float() * 0.37
                    torch.testing.assert_close(momentums[index], expected_momentums[index], rtol=0, atol=0)
                elif update_momentum:
                    # The momentum takes the BF16 sum's increment
                    decay = mu if micro_step == 0 else 1.0
                    increment = expected_sums[index].float() - previous
                    expected_momentums[index] = expected_momentums[index] * decay + increment * 0.37
        for actual, expected in zip(momentums + sums, expected_momentums + expected_sums):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected_norms = torch.tensor(
            [total.double().square().sum().item() for total in expected_sums], dtype=torch.float64
        )
        torch.testing.assert_close(squared_norms, expected_norms, rtol=1e-6, atol=0)
        if update_momentum:
            for momentum, total, grad, mu, nesterov in zip(momentums, sums, grads, mus, [True, False, True]):
                if grad.dtype != torch.bfloat16:
                    continue
                expected = torch.empty_like(total)
                muon_update_input_(
                    momentum.clone(),
                    total,
                    expected,
                    mu=mu,
                    momentum_decay=1.0,
                    momentum_correction=0.0,
                    gradient_scale=0.37,
                    nesterov=nesterov,
                )
                torch.testing.assert_close(grad, expected, rtol=0, atol=0)

    for nesterov in (True, False):
        for decay, correction in ((1.0, 0.0), (1.0, -0.2), (0.95, 0.37)):
            momentum = torch.randn(257, 129)
            gradient_sum = torch.randn(257, 129).bfloat16()
            update = torch.empty(257, 129, dtype=torch.bfloat16)
            expected_momentum = momentum * decay + gradient_sum.float() * correction
            expected_update = expected_momentum * 0.95 + gradient_sum.float() * 0.25 if nesterov else expected_momentum
            muon_update_input_(
                momentum,
                gradient_sum,
                update,
                mu=0.95,
                momentum_decay=decay,
                momentum_correction=correction,
                gradient_scale=0.25,
                nesterov=nesterov,
            )
            torch.testing.assert_close(momentum, expected_momentum, rtol=0, atol=0)
            torch.testing.assert_close(update, expected_update.bfloat16(), rtol=0, atol=0)

    for write_compute in (False, True):
        param = torch.randn(1000)
        delta = torch.randn(1000).bfloat16()
        expected = param * 0.75 + delta.float() * -0.3
        # The BF16 copy may overwrite the update it was computed from.
        muon_apply_(param, delta, decay=0.75, scale=-0.3, compute=delta if write_compute else None)
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
        if write_compute:
            torch.testing.assert_close(delta, expected.bfloat16(), rtol=0, atol=0)

    # One thread sums a long range in one call, where FP32 accumulation alone would drift.
    tensors = [torch.randn(20_000_003).bfloat16(), torch.randn(1025, 67), torch.randn(17).bfloat16()]
    expected_norm = sum(tensor.double().square().sum().item() for tensor in tensors)
    default_threads = torch.get_num_threads()
    try:
        set_num_threads(1)
        assert abs(squared_norm(tensors) - expected_norm) <= 1e-6 * expected_norm
    finally:
        set_num_threads(default_threads)
