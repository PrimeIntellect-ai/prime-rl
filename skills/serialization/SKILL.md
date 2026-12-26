---
name: serialization
description: How to encode data that crosses a process boundary in prime-rl (sockets, ZMQ/HTTP endpoints, collectives, files another process reads). Use when adding or changing a server, an endpoint, a collective, or a checkpoint/state loader.
---

# Serialization

Data that crosses a process boundary is decoded into a known type. Don't use pickle for it.

## Don't use

- `pickle`, `cloudpickle`, `dill`
- `torch.load(..., weights_only=False)`, `np.load(..., allow_pickle=True)`
- torch object collectives (`all_gather_object`, `broadcast_object_list`, `gather_object`, ...)
- vLLM `StatelessProcessGroup.*_obj`, ZMQ `send_pyobj` / `recv_pyobj`

## Use instead

| Data | Use |
|---|---|
| Messages, metadata | JSON, or a `msgspec.Struct` / pydantic model (see `transports/batch/types.py`) |
| Tensors | tensor collectives with explicit dtype and shape; safetensors on disk |
| Non-tensor collectives | `prime_rl.utils.distributed.all_gather_bytes` / `broadcast_bytes` |
| NCCL rendezvous | `prime_rl.utils.nccl.create_nccl_communicator` |
| Checkpoint/state files | `torch.load(path, weights_only=True)`, with `torch.serialization.safe_globals([...])` for our own dataclasses |
| DCP checkpoint loads | `SafeFileSystemReader` and `SafeLoadPlanner` (`prime_rl.trainer.dcp_safety`), or `load_dcp_metadata` for raw `.metadata` bytes; other untrusted pickles: `prime_rl.utils.safe_pickle.AllowlistUnpickler` with exact (module, name) pairs |

Decode into a fixed type, check sizes before allocating, and fail loudly on bad input.

## Check before a PR

```bash
git grep -nE "pickle\.|cloudpickle|dill\.|weights_only=False|allow_pickle=True|_object(_list)?\(|_obj\(|_pyobj" -- src
```
