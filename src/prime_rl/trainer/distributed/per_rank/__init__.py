"""The fused-gather expert-parallel dispatch: `kernels` holds the Triton slot kernels and their launches, `ops` the
slot-map custom ops with their autograd (`sum_slots`, `scatter_slots`), `dispatcher` the dispatchers over NCCL and
without expert parallelism, `fused_gather` the expert compute and `overlapped` the dispatch over copy engines."""
