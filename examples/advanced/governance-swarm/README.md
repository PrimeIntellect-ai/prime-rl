# Side-by-Side: Hive Mind vs Democratic Bureaucracy Swarm RL

Paired Model Factory recipe overlays on `Qwen/Qwen3.6-35B-A3B` (1 trainer node + 1 inference node per arm):

- **Arm A (`hive_mind.toml`):** Phi's 3-founder population RLM with a plain shared Markdown board (`governance` off).
- **Arm B (`democratic_bureaucracy.toml`):** Identical model, compute, tasks, seeds, and `nano-rlm` commit (`178659a`), adding democratic governance (`rlm.board.claim` with 300s TTL, evidence-only posts, `max_rules = 8`, and quorum voting `quorum = 2`).

## Launch on Model Factory Slurm (H200)

```bash
# Arm A: Hive Mind (2 H200 nodes)
uv run rl @ recipes/qwen3.6-35b-a3b/rl.toml @ recipes/qwen3.6-35b-a3b/gpu/rl/h200.toml   @ examples/advanced/governance-swarm/hive_mind.toml   --slurm.partition all --output-dir /home/outputs/gov-swarm-hive

# Arm B: Democratic Bureaucracy (2 H200 nodes)
uv run rl @ recipes/qwen3.6-35b-a3b/rl.toml @ recipes/qwen3.6-35b-a3b/gpu/rl/h200.toml   @ examples/advanced/governance-swarm/democratic_bureaucracy.toml   --slurm.partition all --output-dir /home/outputs/gov-swarm-democratic
```

## Launch on Model Factory Hosted Training (H100, once image tag is built from `feat/democratic-governance-swarm`)

```bash
prime train recipes/qwen3.6-35b-a3b/rl.toml recipes/qwen3.6-35b-a3b/gpu/rl/h100.toml   examples/advanced/governance-swarm/hive_mind.toml   --image-tag <built-tag> --cluster-id t6izhsm8pw2kq36vrbi3n5p2 --no-on-demand

prime train recipes/qwen3.6-35b-a3b/rl.toml recipes/qwen3.6-35b-a3b/gpu/rl/h100.toml   examples/advanced/governance-swarm/democratic_bureaucracy.toml   --image-tag <built-tag> --cluster-id t6izhsm8pw2kq36vrbi3n5p2 --no-on-demand
```
