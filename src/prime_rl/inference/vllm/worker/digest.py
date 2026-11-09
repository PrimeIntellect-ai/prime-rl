"""DEBUG (exp/mx-bitexact): sha1 of every parameter, buffer and tensor attribute of the vLLM model."""

import hashlib

import torch


def weights_digest(worker) -> dict:
    model = worker.model_runner.model
    model = getattr(model, "runnable", model)
    digest, values = {}, {}

    def add(name, tensor):
        data = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
        digest[name] = f"{tensor.dtype}:{tuple(tensor.shape)}:{hashlib.sha1(data).hexdigest()[:16]}"
        if tensor.numel() <= 128 and tensor.is_floating_point():
            values[name] = tensor.detach().float().cpu().tolist()

    for name, tensor in model.named_parameters():
        add(name, tensor)
    for name, tensor in model.named_buffers():
        add("buffer:" + name, tensor)
    for module_name, module in model.named_modules():
        for attr, value in vars(module).items():
            if isinstance(value, torch.Tensor) and not attr.startswith("_") and "kv_cache" not in attr:
                add(f"attr:{module_name}.{attr}", value)
    return {"rank": worker.rank, "digest": digest, "values": values}
