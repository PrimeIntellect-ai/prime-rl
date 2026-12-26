"""Disable only prime-rl's cgroup memory patch when placed on PYTHONPATH for A/B reproducer runs."""

from prime_rl.inference.vllm import cgroup_memory

cgroup_memory.patch_cgroup_memory = lambda: None
