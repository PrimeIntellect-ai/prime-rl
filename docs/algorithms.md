# Algorithms

This page covers the math and the configurable algorithmic components: the algorithm abstraction and its algorithms, how async training and staleness work, the loss components and advantage functions, curricula, and how multi-turn rollouts get merged into training samples.

## Table of Contents

- [The Algorithm Abstraction](#the-algorithm-abstraction)
  - [Model References](#model-references)
  - [The Algorithms](#the-algorithms)
  - [Customizing Components](#customizing-components)
  - [Per-Env Algorithms](#per-env-algorithms)
  - [The Algorithm Classes](#the-algorithm-classes)
- [Async Training & Staleness](#async-training--staleness)
- [Loss](#loss)
  - [Loss Components](#loss-components)
  - [IPO Loss](#ipo-loss)
  - [Custom Loss](#custom-loss)
- [Advantage](#advantage)
  - [Default Advantage](#default-advantage)
  - [Hierarchical GRPO](#hierarchical-grpo)
  - [Self-Play Advantage (RAE)](#self-play-advantage-rae)
  - [Authoring an Algorithm](#authoring-an-algorithm)
  - [Reference Scoring](#reference-scoring)
- [Curricula](#curricula)
- [Multi-Turn Trajectories](#multi-turn-trajectories)
  - [Extension Property](#extension-property)
  - [Best-Effort Interleaving](#best-effort-interleaving)
  - [Renderers](#renderers)
  - [Discontinuous Trajectories](#discontinuous-trajectories)
- [Rollout Prefix Replay](#rollout-prefix-replay)

## The Algorithm Abstraction

A training algorithm in `prime-rl` is configured under `[orchestrator.train.algo]`, where **`type` names the algorithm** (`grpo`, `opd`, `sft`, …) and the class defaults are its vetted setting. It has two parts:

1. **The rollout model** — which model generates train rollouts: the live policy, except for `sft`, which samples from its frozen `teacher` (a [model reference](#model-references)). Group sizing stays on the env config (`group_size`).
2. **The per-token training signal** — credit assignment and loss routing, fused; the algorithm's own parameters sit directly on `algo`. One mapping from a finalized rollout to per-token *(loss component, weight)* pairs — the credit a token gets and the loss that consumes it are two coordinates of the same output. Group-relative algorithms compute one advantage per rollout on the orchestrator, broadcast over its sampled tokens; reference-KL algorithms query a reference model as each rollout finishes, in the env worker that ran it, and keep its prefill logprobs with the rollout's samples for the trainer to evaluate against the live policy. The `type` determines which loss component consumes the action tokens (`rl` / `ce` / `ref_kl`) and what happens to env-provided observation tokens in multi-turn rollouts (masked out by default; `echo` trains on them with weighted CE).

The trainer is algorithm-blind: the loss is a sum of three components (rl, ce, ref_kl), each normalized by its own global token count; per-token streams ship on the wire (the `rl_weights` / `ce_weights` / `ref_kl_weights` component weights plus the `advantages` stream on each training sample) and the trainer just executes them. Adding an algorithm never touches the dispatcher, batch packing, or trainer hot path.

### Model References

`prime-rl` hosts exactly one model: the trainable policy (`[orchestrator.model]`). Every other model an algorithm uses is an external OpenAI-compatible endpoint, declared *inline on the component that uses it*. A model reference is either the string `"policy"` (the live policy) or a frozen hosted model (`name` + `base_url`):

```toml
[orchestrator.train.algo]
type = "opd"

[orchestrator.train.algo.teacher]   # opd's teacher: the frozen model it scores against
name = "Qwen/Qwen3-32B"
base_url = "http://localhost:8001/v1"
```

Model *roles* are algorithm-local vocabulary — each algorithm names its reference on the field where the model is actually used, and there is no shared `teacher` slot. `opd` declares a `teacher` field (the frozen model whose reverse KL the policy distills toward); `sft` declares a `teacher` field too (the frozen model it samples from and imitates); `opsd` self-distills against the live policy and names no model at all. No role exists outside the algorithm that declares it: the dispatcher, sink, and trainer branch on liveness alone, never on what an algorithm calls a model.

So for `opd` and `sft` set `[orchestrator.train.algo.teacher]`; `opsd` needs neither. Both teachers must be frozen endpoints — they are typed `FrozenModelConfig`, so `"policy"` isn't representable (the KL would be identically zero); `opsd`'s teacher *is* the live policy by definition (self-distillation conditioned on a demonstration), so it exposes no reference to configure.

Liveness is a property of the reference, not of any role: rollouts sampled from `"policy"` get version-salted prefix caches, carry sampling logprobs for importance ratios, and go stale as weights update; rollouts and scores from frozen models get a stable prefix cache and never go stale. Frozen models are externally hosted (`base_url` is required) — `prime-rl` never launches or updates them, and each env's algorithm builds its own client pool to the endpoints it declares.

### The Algorithms

The `algo.type` names the algorithm, and each type's class defaults are its vetted setting — picking a type with no other keys IS the algorithm:

```toml
[orchestrator.train.algo]
type = "grpo"  # the default
```

| `type` | Sampling | Loss | What it is |
|---|---|---|---|
| `grpo` | policy | `rl` on actions | Standard group-relative RL. |
| `max_rl` | policy | `rl` on actions | MaxRL ([arXiv:2602.02710](https://arxiv.org/abs/2602.02710)): GRPO's centered reward normalized by the group **mean** instead of the standard deviation — the gradient is unbiased for the order-`group_size` truncation of the maximum-likelihood objective, upweighting hard examples like `1/p`. |
| `rae` | policy | `rl` on actions | RAE (SPIRAL, [arXiv:2506.24119](https://arxiv.org/abs/2506.24119)): reward minus a per-agent EMA baseline of that agent's own rewards — the estimator for multi-agent self-play envs, where the group mean would mix the agents' opposite reward scales. See [Self-Play Advantage](#self-play-advantage-rae). |
| `hierarchical_grpo` | policy | `rl` on actions | GRPO for proposer-solver envs. Solvers are compared only with attempts on the same proposed problem; proposers are compared with the other proposals in the group. See [Hierarchical GRPO](#hierarchical-grpo). |
| `opd` | policy | `ref_kl` on actions | On-policy distillation ([Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)): the policy samples, per-token reverse KL against a reference model as the gradient signal. Needs a `teacher`. |
| `sft` | *(the teacher)* | `ce` on actions | Hard distillation: a frozen model generates rollouts, the policy trains with CE on its tokens. Needs a frozen `teacher` (the model it samples from). |
| `opsd` | policy | `ref_kl` on actions | SDFT ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)): the model is its own reference, conditioned on an expert demonstration. The teacher *is* the live policy (the paper's setting, no extra deployment) — no model to configure. |
| `echo` | policy | `rl` on actions + weighted `ce` on observations | ECHO: standard GRPO plus a cross-entropy loss on env-provided tokens already present in the rollout, selected by message role (needs the renderer's role attribution). Defaults to tool-response bodies at `alpha = 0.1` (ECHO's λ); set `roles` to train other roles, each at its own weight. |

### Customizing Components

Every key beyond `type` is visibly your own assembly — there is no preset layer to diverge from. The vetted setting is the class defaults; what you set is what runs:

```toml
# echo on tool AND user feedback tokens, each at its own weight.
# Setting any role replaces the whole table.
[orchestrator.train.algo]
type = "echo"

[orchestrator.train.algo.roles.tool]
alpha = 0.25

[orchestrator.train.algo.roles.user]
alpha = 0.05
```

A new algorithm is a named class in code, not a config that points at an import path — see [Authoring an Algorithm](#authoring-an-algorithm).

Echo also takes an optional user-supplied token filter that narrows the role selection per rollout — e.g. dropping warning lines from tool output, or tokens the sampler found unlikely:

```toml
[orchestrator.train.algo.filter]
import_path = "my_module.drop_warnings"

[orchestrator.train.algo.filter.kwargs]
patterns = ["WARNING"]
```

```python
# my_module.py — sees the raw rollout (message text, sampling logprobs);
# returns one keep-mask per trainable branch, spanning that branch's
# token_ids. False = never echo-trained.
def drop_warnings(rollout, *, patterns: list[str]) -> list[list[bool]]: ...
```

Component compatibility is enforced by the config types: only `sft` (the `ce` loss) samples from a frozen model — the `rl` and `ref_kl` components need the live policy's own sampling logprobs for importance ratios — and `opd`/`sft` teachers are typed `FrozenModelConfig`, so `"policy"` is not representable (zero KL for `opd`; CE on the policy's own tokens is not a distillation target for `sft`). A group-relative algorithm with `group_size = 1` produces all-zero advantages; the resulting empty batch is caught at runtime (the orchestrator warns and skips it), not at config time.

### Per-Env Algorithms

Both components resolve per environment. Each env inherits `[orchestrator.train.algo]` like any other group default: an env that sets only some params keeps the group's algorithm with those params changed, and an env that sets a different `type` runs its own algorithm. So a single run can mix algorithms across envs — e.g. GRPO on math, ECHO on a terminal env:

```toml
[orchestrator.train.algo]
type = "grpo"

[[orchestrator.train.source]]
name = "math"  # inherits the group's grpo
env.taskset.id = "math"
env.agent.harness.id = "null"
env.agent.runtime.type = "subprocess"

[[orchestrator.train.source]]
name = "terminal"
env.taskset.id = "terminal"
env.agent.harness.id = "bash"
env.agent.runtime.type = "subprocess"
# this env runs its own algorithm
algo.type = "echo"
```

### The Algorithm Classes

At runtime, each env's `TrainEnv` (`prime_rl.orchestrator.envs`) resolves the algorithm's rollout model (the policy, or `sft`'s `teacher`) into the inference pool used for train episodes, and its resolved config builds one of the named algorithm classes in `prime_rl.orchestrator.algo` (one module per algorithm: `algo/grpo.py`, `algo/opd.py`, …) from the algorithm config. Algorithm dispatch is keyed on `algo.type` — it names the algorithm, and each config class's defaults are its vetted parameterization:

| `algo.type` | Class | hook(s) — stage |
|---|---|---|
| `grpo` | `GRPOAlgorithm` | `score_group`: group-norm credit (optional length penalty) |
| `echo` | `EchoAlgorithm` | `score_episode`: weighted ce on observation tokens; `score_group`: group-norm credit (inherited) |
| `max_rl` | `MaxRLAlgorithm` | `score_group`: mean-normalized group credit |
| `rae` | `RAEAlgorithm` | `score_group`: per-agent EMA-baseline credit |
| `hierarchical_grpo` | `HierarchicalGRPOAlgorithm` | `score_group`: GRPO baseline per episode for solvers, per group for the proposer |
| `opd` | `OPDAlgorithm` | `score_sample`: own-context prefill under the teacher |
| `opsd` | `OPSDAlgorithm` | `score_sample`: demo-conditioned prefill under the live policy |
| `sft` | `SFTDistillAlgorithm` | no credit assignment; CE on sampled tokens |

Algorithms operate on native verifier artifacts and annotate their message graphs directly:

- `async score_episode(episode)` — rollout-local, per-token work on the trace graph (loss weights), in the env worker that ran the episode, before it keeps the episode's training samples.
- `async score_sample(token_ids, sampled, context)` — model-calling scoring of one kept sample (reference logprobs), in the replica's sample server, retried and bounded by `[serve.scoring]`. `sample_context(episode, trace)` gathers what it needs of the trace in the env worker; `bind(client, model)` connects its models in the sample server.
- `async score_group(episodes)` — group-relative scoring after the cohort completes.

The env worker calls `score_episode` through `finalize_episode`, which skips episodes with no trainable sampled tokens, then keeps each trainable branch's per-token columns (tokens, masks, logprobs, policy versions, loss weights) as a sample in its replica's sample server, which runs `score_sample` on it. The orchestrator only references the samples: it calls `score_group` once a group completes. Credit is one advantage per trace (`assign_advantage`), plus an optional rl loss weight (`assign_rl_weight`), both kept in the trace head's `info`. An advantage that is a shaped reward minus a baseline goes through `assign_reward_advantage(trace, shaped_reward, baseline)`, which also keeps the shaped reward for the `shaped_reward` metrics. An algorithm that credits tokens unevenly assigns one advantage per trainable token of a branch instead (`assign_advantages(trace, branch, values)`); `token_layout(trace)` gives each branch's trainable tokens per sampled node, which is how many values it takes and where its turns start. The head carries that layout, so the orchestrator never needs the rollout's tokens to size the values. A trace credited per token uses token advantages on every branch, and a branch assigned none gets 0.0. The trainer fetches each admitted sample and spreads the advantage and rl weight over its sampled tokens; token advantages the orchestrator writes into the sample in the sample server, as one more column, before the sample can ship.

The algorithm config states which loss component its action tokens feed (`action_loss_type`, a class variable on each config class). Every class is constructed with its algorithm config plus the one host-owned resource it can't rebuild — the live policy clients (`self.clients`). Everything else an algorithm needs it builds from its own config in `setup()`: `opd` connects its frozen `teacher`; `opsd` builds the renderer for its demonstration hint from the policy's renderer config and tokenizer. Writing your own algorithm is subclassing `Algorithm` and overriding the hooks its signal needs (see [Authoring an Algorithm](#authoring-an-algorithm)).

## Async Training & Staleness

`prime-rl` is asynchronous by default. The trainer and inference always run one step overlapped: while the trainer is producing $\pi_n$ from rollouts at step $n$, inference is already generating the rollouts for step $n+1$ using $\pi_{n-1}$. With matched trainer and inference step times this produces fully-overlapped pipeline parallelism — neither side ever idles.

![Async pipeline: trainer step n produces $\theta_n$, inference at step n samples with $\theta_{n-1}$](assets/async-pipeline.png)

At step $n = 1, 2, 3, \dots$:

- **Trainer** produces policy $\pi_n$ with weights $\theta_n$ from rollouts $(x_n, y_n)$.
- **Inference** produces rollouts $(x_n, y_n)$ from policy $\pi_{\max(0,\,n-1)}$.

Step indices are 1-indexed; policy versions are 0-indexed, with $\pi_0$ the base model. At step 1 inference samples from $\pi_0$.

Long rollouts span several weight updates, and finished rollouts can wait in the queue before a batch ships. Staleness measures how far behind the trained policy the sampled tokens are:

- **Token staleness** is the policy version a batch trains on ($n-1$ at step $n$) minus the policy version that sampled the token. Engines label each sampled token with that version. Tokens without a label (Dynamo engines) take their rollout's dispatch version.
- **Rollout staleness** is the max token staleness of the rollout. It splits into **in-flight** staleness (weight updates between the rollout's oldest token and its completion) and **in-queue** staleness (weight updates while the rollout waits to ship).

`orchestrator.max_staleness` (default 16) bounds token staleness. The orchestrator masks tokens past the bound out of the loss, and drops a sample only when no token is left to train.

A fresh token still attends to the KVs of every earlier token, and the oldest of those KVs come from the rollout's dispatch version. `orchestrator.strict_staleness` (default `true`) bounds that KV staleness too. A rollout then counts as old as its dispatch version. The orchestrator drops queued rollouts past `max_staleness` whole, and cancels in-flight groups past it before each weight update. No trained token attends to a KV older than `max_staleness`.

The orchestrator ships each sample's per-token staleness to the trainer. The trainer logs the mismatch KL per log2 staleness bin (`0`, `1`, `2-3`, `4-7`, …, `64+`) as `mismatch_kl_by_staleness/{bin}/{mean,std,max}`. Use these metrics to separate the drift that staleness causes from the trainer–inference numerical mismatch: bin `0` holds only the numerical mismatch.

## Loss

### Loss Components

The training loss is a **sum of three components**, each with its own per-token weight stream and its own normalization:

$$
\mathcal{L} = \frac{\sum \mathcal{L}_{rl}}{N_{rl}} + \frac{\sum \mathcal{L}_{ce}}{N_{ce}} + \frac{\sum \mathcal{L}_{ref\_kl}}{N_{ref\_kl}}
$$

- `rl` — the configured RL loss (`[trainer.loss]`): IPO by default, or optionally [IcePop](#icepop-loss) or a [custom loss](#custom-loss). Fed by the advantage-assigning algorithms (`grpo`, `max_rl`, `rae`, `hierarchical_grpo`, and `echo`'s action tokens).
- `ce` — masked NLL. Used for frozen-model tokens (`sft`) and env-observation tokens (`echo`).
- `ref_kl` — the per-token reverse KL to a reference model ($\log \pi_{\text{ref}} - \log \pi$) as the policy-gradient signal, importance-ratio corrected with a one-sided trust region (`opd`, `opsd`). Requires `ref_logprobs` from a [reference scoring](#reference-scoring); the scoring model must be a vLLM server (it's the only one that exposes `prompt_logprobs`).

Each sample's component membership is a set of per-token weight streams (`rl_weights` / `ce_weights` / `ref_kl_weights`), kept by the env worker and applied by the trainer: a weight scales that component's per-token loss, `0.0` leaves the token out of the component entirely (mask *and* denominator), and components may overlap on the same token — their gradients sum. Each $N$ is the global (all-reduced) count of that component's member tokens — for `rl`, the sum of its weights, which is the same count while weights are 0/1 — so the components don't dilute each other: adding echo observation tokens never changes the rl term's effective per-token learning rate, and an sft env packed next to a GRPO env doesn't soften its gradient. Tokens of different components pack freely into the same micro batch, and a plain GRPO run ships no weight streams at all (absent streams mean rl weight 1.0 on every trainable token — the unchanged hot path). Advantages are one value per rollout, which the trainer broadcasts over its completion tokens, or a column of the sample for an algorithm that credits per token; algorithms with no rl credit (opd, opsd) assign none.

The trainer divides by these counts after backward, so activation gradients are independent of batch size. With $L_c$ the loss sum of component $c$, it backpropagates $\sum_c L_c \max_{c'} N_{c'} / N_c$ and then divides the parameter gradients by $\max_c N_c$.

### IPO Loss

The default RL loss is INTELLECT Policy Optimization (IPO). It is an importance-weighted policy-gradient term. A symmetric trust region removes tokens whose absolute probability change exceeds $\epsilon$:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_t
\mathbb{1}\!\left(\left|\pi(y_t)-\mu(y_t)\right| \le \epsilon\right)
\tau_A \hat{A}_t \frac{\pi(y_t)}{\mu(y_t)}.
$$

$\mu$ is the policy that generated the rollout. $\pi$ is the current trainer policy. $\hat{A}_t$ is the token-level advantage. The trust region uses the sampled token probabilities, not their ratio.

The knobs under `[trainer.loss]` are:

| Knob | Default | What it does |
|---|---|---|
| `eps` | 0.3 | Maximum absolute probability change before a token is masked. |
| `adv_tau` | 1.0 | Temperature on the advantage term. |

Omit `[trainer.loss]` to use these defaults. Set `type = "ipo"` when you specify the section. The `ce` and `ref_kl` components are fixed and unaffected by `[trainer.loss]`.

See [IPO](ipo.md) for why IPO masks by probability instead of ratio, and the GLM-4.5-Air ablation against IcePop behind `eps = 0.3`.

### IcePop Loss

IcePop is an opt-in RL loss that drops tokens whose trainer-to-inference
importance ratio falls outside a fixed acceptance band, introduced to stabilize
MoE RL in [Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale
Mixture-of-Experts Reasoning Models](https://arxiv.org/abs/2510.18855). Accepted
tokens retain the importance-weighted policy-gradient term:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_t
\mathbb{1}\!\left(\alpha \le \frac{\pi(y_t)}{\mu(y_t)} \le \beta\right)
\tau_A \hat{A}_t \frac{\pi(y_t)}{\mu(y_t)}.
$$

Enable it explicitly:

```toml
[trainer.loss]
type = "icepop"
ratio_low = 0.2
ratio_high = 5.0
```

| Knob | Default | What it does |
|---|---|---|
| `ratio_low` | 0.2 | Lower accepted trainer-to-inference probability ratio. |
| `ratio_high` | 5.0 | Upper accepted trainer-to-inference probability ratio. |
| `adv_tau` | 1.0 | Temperature on the advantage term. |

### IcePop with Score Centering

Enable [score centering](https://arxiv.org/abs/2609.20807) on IcePop:

```toml
[trainer.loss]
type = "icepop"
score_centering = true
score_centering_topk = 128
```

Training sampling requires positive temperature. With untruncated sampling
(`top_p = 1`, no `top_k`), the captured head retains full-vocabulary normalization
and the trainer approximates the remaining sampler mass as proportional to its own tail.

With truncated sampling (top-p, top-k, or both), the launcher enables sampling replay
and the server captures the sampler's probability for every token of each recorded
support, at any width. The renderer retains the complete recorded support; the trainer normalizes over that same support and computes exact
centering on it, without a tail approximation. `score_centering_topk` only controls
the captured head for untruncated sampling. The existing sampling-replay limits and
eval requirements apply (see [Sampling Replay](inference.md#sampling-replay)).

With `w_v = (p_v/q_v) * 1[ratio_low <= p_v/q_v <= ratio_high]`, the update is
`A * (w_a * grad(log p_a) - sum_v q_v*w_v*grad(log p_v))`. The correction applies
even when the sampled action is rejected. All centering coefficients are detached.
The modeled tail has a constant importance ratio, so all tail actions are accepted
or rejected together. Both tail masses are floored at `1e-6` for stability.
This is an approximation to the unknown sampler tail, not exact full-distribution
centering. The IcePop ratio band remains `[0.2, 5]` by default.

The launcher configures probability capture automatically. Standalone inference
servers need `enable_return_sampling_mask = true`: the sampler captures the head on
the GPU from the processed distribution, next to the sampling mask, so vLLM returns
no logprobs for these requests. The renderer requests two extra candidates to recover
a head independent of the sampled action, excluding ties at the head boundary. Missing
heads fail explicitly. Compact HTTP transport packs token IDs and probabilities into
binary buffers.

Metrics report `score_centering/replayed` (the fraction of RL tokens centered exactly over a
replayed support; the rest use the head and modeled tail), captured sampler
`score_centering/head_mass`, modeled `score_centering/tail_scale`, and
`score_centering/logit_correction_l1` (the baseline's logit-gradient L1 norm before advantage
scaling).

### Custom Loss

`[trainer.loss] type = "custom"` replaces the `rl` component. The loss is computed **per sequence**: you write a function that takes one sequence's tensors and returns a scalar loss. The trainer iterates and aggregates. `inputs.loss_mask` selects exactly the rl member tokens (for a plain GRPO run, all trainable tokens).

```python
# my_module.py
import torch
from prime_rl.trainer.rl.loss import LossInputs, LossOutputs

def ppo_clip_loss(inputs: LossInputs, clip_eps: float = 0.2) -> LossOutputs:
    ratio = torch.exp(inputs.trainer_logprobs - inputs.inference_logprobs)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    surr1 = ratio * inputs.advantages
    surr2 = clipped * inputs.advantages
    loss = -torch.min(surr1, surr2)[inputs.loss_mask].sum()
    return LossOutputs(
        loss=loss,
        metrics={
            "clip_frac": (ratio != clipped)[inputs.loss_mask].float().mean(),
        },
    )
```

Wire it up:

```toml
[trainer.loss]
type = "custom"
import_path = "my_module.ppo_clip_loss"

[trainer.loss.kwargs]
clip_eps = 0.2
```

The dataclasses:

```python
@dataclass
class LossInputs:
    trainer_logprobs: Float[Tensor, "seq"]      # current policy
    inference_logprobs: Float[Tensor, "seq"]    # rollout-time policy
    ref_logprobs: Float[Tensor, "seq"] | None   # set by reference-scoring algorithms
    advantages: Float[Tensor, "seq"]
    loss_mask: Bool[Tensor, "seq"]              # this component's member tokens
    loss_weights: Float[Tensor, "seq"] | None   # the component's weight stream (None = 1.0)

@dataclass
class LossOutputs:
    loss: Float[Tensor, ""]
    metrics: dict[str, Tensor]
```

Anything you put in `metrics` is averaged across sequences and logged with the other trainer metrics.

## Advantage

The per-token training signal is set by `algo.type` and the [algorithm](#the-algorithm-abstraction)'s parameters — every signal is a per-token advantage stream, varying in evaluation site (orchestrator vs. trainer). The `algo.type` values:

| Type | Component | Effect |
|---|---|---|
| `grpo` | `rl` | Group-norm: reward minus per-group baseline, optional length penalty. |
| `max_rl` | `rl` | Mean-normalized group credit (maximum-likelihood RL). |
| `rae` | `rl` | Reward minus a per-agent EMA baseline (SPIRAL's role-conditioned advantage estimation) — for multi-agent self-play envs. |
| `hierarchical_grpo` | `rl` | GRPO for proposer-solver envs: solvers are compared within one proposed problem, while proposers are compared across proposals. |
| `echo` | `rl` + `ce` | Group-norm on action tokens, plus weighted CE on env-provided tokens selected by message role (each role's `alpha` is its ECHO λ), optionally narrowed by a user filter. |
| `opd` | `ref_kl` | On-policy distillation: per-token reverse KL to a reference model (`teacher`, an inline frozen hosted model), evaluated in the trainer from shipped reference logprobs. No credit — rollouts keep `advantages = None` and ship no advantage stream; `group_size` only fans out sampling. |
| `opsd` | `ref_kl` | SDFT: per-token reverse KL to a demo-conditioned reference. No credit — rollouts keep `advantages = None` and ship no advantage stream. |
| `sft` | `ce` | Cross-entropy on the sampled tokens. Assigns no advantage — trains on every sampled token. |

### Default Advantage

The default advantage is per-group reward minus per-group baseline (DR-GRPO without std normalization). For each prompt's group of `group_size` rollouts, every token in rollout $i$ receives advantage $s_i - \bar{s}$ where $\bar{s}$ is the group mean.

This is intentionally simple — it does the right thing for most envs. Write a named algorithm class when you need group-aware shaping that depends on trajectory metadata (sub-agent rollouts, relative-rank shaping, …) — see [Authoring an Algorithm](#authoring-an-algorithm).

Algorithms whose credit is relative to the group (`grpo`, `max_rl`, `hierarchical_grpo`) never train on groups where every trainable rollout has the same reward, since such a group earns no advantage. Those groups are still observed by the curriculum sampler but are dropped before scoring and training. `echo` keeps them for its `ce` term, which needs no reward contrast; their `rl` advantage is 0, and a length penalty does not shape them. Rewards can have any range and sign, so a group of unequal negative rewards trains. `rae` scores against a running per-agent baseline, and distillation algorithms (`opd`, `opsd`, `sft`) and `debug` train on all groups regardless of reward.

Whether a rollout solved its task comes from the env: verifiers stamps `Trace.passed` from `Task.passed`. A task that gives no verdict (`None`, the default) gets one only when every reward in its group is 0 or 1, and then a reward of 1 passes. A group is solved-all when every rollout passed and solved-none when none did. These drive the `solved_all` / `solved_none` metrics, `pass@k`, and the length penalties below. Groups without a verdict are left out of the solve rates and `pass@k`. The length penalty, the pass-rate window and the difficulty pool count `reward >= 1` as passed for them, log a warning once per env, and count them under `train/{agg,<env>}/all/groups_without_verdict`. Define `Task.passed` for tasks with partial-credit or signed rewards.

Use `curriculum.min_pass_rate` and `curriculum.max_pass_rate` to filter training groups and control which tasks the difficulty pool draws again. Set defaults on `[orchestrator.train.curriculum]` or override either bound in a source's `curriculum`. The pass rate is the fraction of trainable traces that passed, as defined above. For example, if four traces survive and two pass, the rate is 0.5 regardless of the requested group size.

The bounds are inclusive and default to `[0, 1]`. All algorithms apply the window, including distillation and `debug`. The curriculum observes groups outside the window. The orchestrator skips scoring and length penalties for those groups and draws replacements to fill the batch.

```toml
[orchestrator.train]
group_size = 32

[orchestrator.train.curriculum]
max_pass_rate = 0.85  # Skip groups with 28 or more passes out of 32.
```

The orchestrator counts skipped groups under `train/{agg,<env>}/all/skipped_groups/{uniform_reward,below_min_pass_rate,above_max_pass_rate}`. The uniform-reward check takes precedence, so each skipped group counts once. Effective metrics cover only the groups that trained.

The default `difficulty_pool` sampler stops drawing a task when all trainable traces pass or the pass rate falls outside the window. With `min_pass_rate = 0`, a task with zero passes remains eligible. In the example above, the sampler can retry tasks with 0–27 passes out of 32. A group without a verdict leaves the task's rate unchanged.

The sampler keeps the latest trainable pass rate across checkpoints. A group without trainable traces leaves the rate unchanged. Live updates to either bound apply to the next draw. A result from an in-flight group can make a task eligible again. Sampling raises an error if every task has zero weight. The `standard` sampler continues cycling through tasks regardless of their results.

Filtering on a group's own outcome biases the policy gradient because even a group with 14/16 passes carries learning signal. To adjust sampling frequency while retaining that signal, leave the window at `[0, 1]` and tune `curriculum.sampler.pools`.

A **length penalty** (`length_penalty` on the `grpo`-family algorithms) can be layered on top to discourage rambling. The `linear` penalty subtracts a single penalty, scaled by the group's pass rate (the fraction of rollouts that passed), from each reward before the GRPO baseline, combining output tokens (`num_output_tokens_weight`), input / context tokens (`num_input_tokens_weight`), and turns (`num_turns_weight`) — each normalized by the group's own max for that quantity, with `num_input_tokens_weight` and `num_turns_weight` defaulting to `0.1`.

```toml
[orchestrator.train.algo]
type = "grpo"

[orchestrator.train.algo.length_penalty]
type = "linear"
```

The opt-in `linear-subagent` penalty uses the same coefficients and group normalization, summing output and newly introduced input tokens within each branch. It assumes branches do not share physical prefixes. Its `subagent_token_weight` defaults to `0`, excluding subagent input and output tokens; `1` counts them fully. An empty length-penalty block selects `linear`.

```toml
[orchestrator.train.algo.length_penalty]
type = "linear-subagent"
subagent_token_weight = 0.0
num_turns_weight = 0.0
```

Subagent membership follows harness-declared `subagent_call`, `continuation`, `compaction_attempt`, and `compaction` edges, including nested subagents at the same weight. Return, cancel, message, and unknown edges do not propagate membership. Calls without subagent attribution count fully. Root coordination tokens still count. The multiplier does not change the turns term, training-token weights, or the length-weighted baseline's token counts; set `num_turns_weight = 0` to disable the turns term, as above.

The `cost` penalty charges each rollout for its own cost instead of against its group: its reward becomes $r - \min(1, \lambda C)$, with $C = w_{out} \cdot \text{output} + w_{in} \cdot \text{input}$ in tokens (input is new input, counted once, as the `linear` penalty counts it; subagent tokens count like the main agent's) and $\lambda$ the `weight`, in reward per cost token. This is the $R = S - \lambda_e C$ of Cognition's SWE-2: set $\lambda_e$ per source to the slope of the base model's reward-vs-cost Pareto curve at that source's reasoning effort, so that moving along the curve leaves the objective unchanged to first order and only pushing the curve up raises it. It applies to every rollout in trained groups, solved or not, and does not scale with the group's pass rate; groups where no rollout passed and no reward is above 0 are not charged, since a cost there would teach the policy to give up early. The penalty is linear, so a token budget would only rescale $\lambda$.

A rollout whose stop condition is in `skip_stop_conditions` keeps its reward as is. List a framework limit or a `@vf.stop` name there, and give that stop a fixed reward in the env (`scoring.skip` or `@vf.stop(skip_scoring=...)`). The default is `["max_turn_tokens"]`: a rollout that hits the per-turn cap gets its fixed reward with no cost on top. Run-wide caps such as `max_turns` or the token budgets bound every rollout alike, so they keep the cost by default.

```toml
[orchestrator.train.source.algo.length_penalty]
type = "cost"
weight = 4e-6                # reward per cost token (lambda_e)
num_output_tokens_weight = 1.0
num_input_tokens_weight = 0.25
skip_stop_conditions = ["max_turn_tokens"]
```

A **length-weighted baseline** (`length_weighted_baseline = true` on the `grpo`-family algorithms) replaces the plain group mean with $b = \sum_i L_i s_i / \sum_i L_i$, where $L_i$ is the number of trainable (policy-sampled, loss-masked) tokens of rollout $i$, summed across all its turns; it applies after the length penalty. With token-level loss normalization, long rollouts carry more gradient weight, so this baseline makes the per-token advantage zero-mean across the group's tokens rather than across rollouts.

The reward an advantage derives from, after every shaping step such as the length penalty, is logged next to `reward` as `shaped_reward`: `train/{agg,<env>}/{all,effective}/<agent>/shaped_reward/{mean,max,min,p10,p90}`. For a binary task `reward` is the solve rate, while `shaped_reward` is the objective the advantages train. `grpo`, `echo`, `hierarchical_grpo` and `rae` log it; `max_rl` normalizes by the group mean instead of subtracting a baseline, so it does not.

**Prompt-mean loss aggregation** (`loss_aggregation = "prompt"` on `grpo` and `echo`; default `"token"`). By default every `rl` token in the batch weighs the same, so prompts whose groups produce long trajectories dominate the gradient. With `"prompt"`, the loss is MiMo-V2.6's prompt-mean (Eq. 1): the mean over prompt groups $q$ of $\frac{1}{T_q}\sum_{t \in q} \mathcal{L}_{rl,t}$, where $T_q$ is the group's total trainable tokens. MiMo uses it to keep response length from growing too fast. `score_group` gives each trainable token of the group the `rl` weight $1/T_q$, so each group's weights sum to 1 and $N_{rl}$ (the summed weights) is the number of groups in the step. Zero-advantage tokens are still dropped from the `rl` component, so a group with a zero-advantage rollout keeps less than its full weight of 1. All envs with an `rl` loss in a run must use the same `loss_aggregation`.

```toml
[orchestrator.train.algo]
type = "grpo"
loss_aggregation = "prompt"
```

### Hierarchical GRPO

GRPO gives each rollout its reward minus the average reward of comparable rollouts. In an ordinary single-agent group, every rollout answers the same task, so one group average is enough.

A proposer-solver env is different. Starting from one source task, it produces several proposed problems, then runs several solver attempts on each problem:

```text
one source task
├── proposed problem A
│   ├── proposer trace
│   ├── solver attempt 1
│   └── solver attempt 2
└── proposed problem B
    ├── proposer trace
    ├── solver attempt 1
    └── solver attempt 2
```

The solver attempts for A should not be compared with the solver attempts for B: the two problems may have very different difficulty. Proposer and solver rewards should not be compared either: they measure different jobs.

`hierarchical_grpo` therefore chooses the average separately for each role:

| Trace | Compared with | Why |
|---|---|---|
| Solver | Other solver attempts on the same proposed problem | They attempted the same problem. |
| Proposer | Other proposer traces in the group | They started from the same source task and proposed alternatives. |

For example, if three solvers receive rewards `[1, 1, 0]` on one proposed problem, their average is `2/3` and their advantages are `[1/3, 1/3, -2/3]`. Solver rewards from other proposed problems do not affect those values. The proposers are scored separately according to how useful their problems were for the solvers, then compared with the other proposers in the group.

Configure which roles are compared within a single proposed problem with `episode_agents`. For `proposer-solver`, that role is `solver`:

```toml
[orchestrator.train.algo]
type = "hierarchical_grpo"
episode_agents = ["solver"]

[[orchestrator.train.source]]
name = "proposer-solver"
group_size = 4  # proposed problems per source task
env.n = 4  # solver attempts per proposed problem
env.taskset.id = "proposer-solver"
env.proposer.harness.id = "null"
env.proposer.runtime.type = "subprocess"
env.solver.harness.id = "null"
env.solver.runtime.type = "subprocess"
```

`group_size` controls how many problems are proposed from each source task. `env.n` controls how many solvers attempt each proposed problem. If a comparison contains only one trace—for example, a solver when `env.n = 1`—its advantage is zero.

This algorithm is accepted only for proposer-solver envs. Use the env's `train_proposer` and `train_solver` settings if you want to train only one role.

### Self-Play Advantage (RAE)

Group-relative baselines assume the group is exchangeable attempts by one agent. A multi-agent self-play env breaks that: one episode yields one trace per agent, all trainable, and in a zero-sum game the rewards sum to ~0 whatever the policy does — the group mean carries no information, and centering against it converts any structural asymmetry (a first-mover edge) into permanent credit for one agent.

`rae` implements SPIRAL's role-conditioned advantage estimation ([arXiv:2506.24119](https://arxiv.org/abs/2506.24119)): each agent keeps an exponential-moving-average baseline of its own rewards, and every trace's advantage is its reward minus its agent's baseline — measured against the *pre-update* baseline (the unbiased order), then folded in at `decay` (SPIRAL's α, default 0.95). The algorithm instance is per-env, so baselines are keyed per (env, agent) — the paper's per (game, role). Advantages are not normalized, and `group_size` is free (RAE needs no sibling rollouts; `group_size = 1` is fine). Baselines live in orchestrator memory and re-warm from 0 over ~`1/(1 − decay)` traces per agent after a restart.

```toml
[orchestrator.train.algo]
type = "rae"
decay = 0.95

[[orchestrator.train.source]]
name = "kuhn-poker"
env.taskset.id = "kuhn-poker"
env.player0.harness.id = "null"
env.player0.runtime.type = "subprocess"
env.player1.harness.id = "null"
env.player1.runtime.type = "subprocess"
```

Both of `kuhn-poker`'s agents late-bind to the run's own model — shared-policy self-play against a continuously improving opponent. Pin one agent to a frozen endpoint (`env.player1.model = ...`) for asymmetric play; its traces are marked untrainable by the env and never reach the advantage computation. A single-agent env under `rae` degrades to REINFORCE with an EMA baseline.

### Authoring an Algorithm

There is no config hook that points at user code — a new credit-assignment scheme is a new named algorithm in the repo. Subclass `Algorithm`, assign credit in the scoring hook whose timing fits your signal, and register the class:

```python
# src/prime_rl/orchestrator/algo/my_algo.py
import torch

from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.routing import assign_advantage


class MyAlgorithm(Algorithm):
    async def score_group(self, episodes):
        traces = [trace for episode in episodes for trace in episode.traces]
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        advantages = ...  # one value per trace
        for trace, advantage in zip(traces, advantages.tolist(), strict=True):
            assign_advantage(trace, advantage)
```

Add a typed `MyAlgoConfig` to `prime_rl.configs.blocks.algorithm` and its discriminated union, then register `"my_algo": MyAlgorithm` in `ALGORITHM_CLASSES`. Pick `score_episode` for rollout-local work on the trace graph, `score_sample` for model calls on a rollout's samples, and `score_group` for group-relative credit. `assign_advantage` credits every sampled token on the trace's trainable branches with one value.

Curriculum admission and metrics read each trace's advantage after group scoring.

### Reference Scoring

`OPDAlgorithm` / `OPSDAlgorithm` do their model I/O in `score_sample`: as each episode finishes, its replica's sample server queries a reference for each kept sample and keeps the sampled-token reference logprobs with it:

- `opd` — score each sample's own context under the `teacher` (a frozen [model reference](#model-references)) via prefill; fills `ref_logprobs` for the `ref_kl` loss component (on-policy distillation). The `teacher` is typed `FrozenModelConfig`, so `"policy"` isn't representable (the KL would be identically zero).
- `opsd` — SDFT: prepend an expert demonstration as a leading system message (`template`, with a `{demonstration}` placeholder) and score the sample under that demo-conditioned context. The sample is scored verbatim (`hint_block + token_ids`, slicing the hint's logprobs back off), so the join is BPE-clean and it's robust to tool/multimodal prompts and any number of turns. The scoring reference *is* the live policy — self-distillation names no teacher. opsd tokenizes the hint block with the policy's renderer (`orchestrator.renderer`) and tokenizer. The demonstration is read from the example's `info[demo_key]`, falling back to a top-level rollout field of the same name (e.g. `answer`).

```toml
[orchestrator.train.algo]
type = "opsd"
demo_key = "demonstration"
```

Scoring runs before curriculum admission, so a rollout that is later rejected still costs its reference compute.

The orchestrator filters samples with no training signal. This includes samples with zero advantage on all RL tokens. Samples that still carry CE or reference-KL components are retained. Filtering an RL token also removes its trainer/inference mismatch-KL contribution.

`orchestrator.constant_trainer_batch_size` defaults to `true`. The orchestrator filters samples before they count toward the batch target. It collects replacements, so rollout-based batches contain `orchestrator.batch_size` training traces. Set the option to `false` to filter after collection without replacement. This setting can improve orchestrator throughput, but it produces smaller trainer batches.

## Curricula

Each training source has a `Curriculum` composed from one `TaskSampler` and any number of named `AdmissionGate`s. The sampler chooses tasks and observes every finalized `list[vf.Episode]`; each gate inspects the same native episodes. The group trains only if every gate admits it. Rejected groups remain observable while the orchestrator samples again to fill the batch.

Leave `curriculum.sampler` unset to keep the default sampler below. Setting only gates or the pass-rate window does not change the sampler.

Samplers and gates can be stateful. Their `state_dict`, `load_state_dict`, and `metrics` methods are included in orchestrator checkpoints and logged under `curriculum/<env>/`.

Three small implementations are included:

- `DifficultyPoolSampler` samples finite tasksets with replacement and is the default for finite RL sources excluding `debug`. Eligible tasks have weight 1. Tasks without a trainable result use `unseen_weight`, which defaults to 1. The sampler reports counts under `sampler/pool/{unseen,eligible,filtered}`. It uses each task's pass rate directly, so rewards `[2, 0]` give a 50% pass rate and `[1, 1]` give 100%.
- `StandardSampler` advances the task iterator and cycles finite tasksets in source order. It is used by default for streaming tasksets, `debug`, and distillation algorithms (`opd`, `opsd`, `sft`).
- `AdvRangeGate` rejects a group when every trainable-token advantage falls inside `reject_min` through `reject_max`. Unlike the built-in token filter, it can reject a configurable advantage range. Groups without an advantage stream are admitted.

For custom weights, define `curriculum.sampler.pools`. These pools replace the default weights inside the pass-rate window, including the weight of fully solved tasks. The sampler assigns each observed task to a named pool by its latest mean reward. Each threshold is an inclusive upper bound, and the highest pool also takes larger rewards. Tasks outside the pass-rate window always have zero weight. The example below gives tasks with a mean reward at most 0.5 twice the weight of other tasks inside the window.

```toml
[orchestrator.train.source.curriculum.sampler]
type = "difficulty_pool"

[orchestrator.train.source.curriculum.sampler.pools.hard]
threshold = 0.5
weight = 2.0

[orchestrator.train.source.curriculum.sampler.pools.easy]
threshold = 1.0
weight = 1.0

[orchestrator.train.source.curriculum.gates.low_signal]
type = "advantage_range"
reject_min = -0.05
reject_max = 0.05
```

## Multi-Turn Trajectories

For multi-turn rollouts (tool use, browser environments, long conversations), `prime-rl` records each LLM request/response as an independent **trajectory step** and merges them at training time using best-effort interleaving — with [renderers](#renderers) as the mechanism that keeps the merge safe by construction.

### Extension Property

A sequence of trajectory steps has the **extension property** when each successive step's prompt contains all previous prompts and completions as an exact prefix. The trainer relies on this property — when it holds:

- Multiple steps merge into one training sample.
- Compute scales as $O(T)$ in the trajectory length.

When it breaks (chat template strips past thinking, environment compacts context, an agent hands off to a sub-agent, etc.), the trainer starts a new training sample from that step:

- Graceful fallback to multiple samples — no corrupted data.
- Worst case (every step breaks extension) is $O(T^2)$.

### Best-Effort Interleaving

Concretely:

```
5-step trajectory where extension breaks at step 4:

steps 1–3: extension holds   → merged into Sample 1
step 4:    extension breaks  (e.g. thinking stripped from history)
steps 4–5: extension holds   → merged into Sample 2

result: 2 training samples instead of 5
```

The orchestrator enforces an **exact prefix invariant**: the prompt at turn $t$ must be the exact concatenation of prior messages exactly as the LLM originally generated them. If turn 2's prompt is `U1, A1', U2` while `A1' ≠ A1`, the orchestrator can't safely merge — either choice produces logprob drift between trainer and inference. Starting a fresh sample is the only correct behavior, so that's what happens.

### Renderers

Best-effort interleaving works because the renderer guarantees the exact-prefix invariant *by construction* — it never re-renders prior turns, so it can't lose tokens to chat-template normalization, BPE retokenization drift, or thinking stripping. A renderer turns a model's chat template into a Python object that can:

- `render_ids(messages)` — tokenize messages to ids the inference engine accepts.
- `parse_response(completion_ids)` — recover structured `(content, reasoning_content, tool_calls)` from sampled ids.
- `bridge_to_next_turn(prev_prompt_ids, prev_completion_ids, new_messages)` — extend the previous turn's tokens verbatim with the new environment turn, instead of re-rendering history.

When `bridge_to_next_turn` succeeds, the trainer sees the exact token stream the sampler produced; when it can't be proven safe (e.g. the renderer is `DefaultRenderer` and the template's stop sequence is unknown), it returns `None` and the orchestrator falls back to a full re-render — which triggers the new-sample fallback above.

A common source of breakage in the absence of a hand-coded renderer is models like Qwen3 whose chat templates strip past `<think>` blocks across user turns:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
messages = [
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "<think>R1</think>A1"},
    {"role": "user", "content": "U2"},
]
tok.apply_chat_template(messages[:1], tokenize=False)
# <|im_start|>user
# U1<|im_end|>

tok.apply_chat_template(messages, tokenize=False)
# <|im_start|>user\nU1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nU2<|im_end|>
# (the <think>R1</think> from turn 2 is gone)
```

Hand-coded renderers ship for `qwen3`, `qwen3-vl`, `qwen3.5`, `qwen3.8`, `qwen4`, `glm-5`, `glm-4.5`, `minimax-m2`, `deepseek-v3`, `kimi-k2`, `kimi-k2.5`, `nemotron-3`, `gpt-oss`; anything else falls back to `DefaultRenderer` (a generic `apply_chat_template` wrapper). Pick one via:

```toml
[orchestrator.renderer]
name = "auto"   # detect from tokenizer; pass an explicit name for fine-tunes
```

A renderer outside the `renderers` package loads as a custom renderer: `name = "custom"` with `import_path = "my_module.Class"` (or `path/to/file.py:Class`), see [Custom renderers](training.md#dataset-format).

For the full design rationale (failure modes ruled out, empirical token-identity comparison against `apply_chat_template`, when to write a hand-coded renderer), see [the renderers writeup on the Prime Intellect blog](https://www.primeintellect.ai/blog/renderers) — the canonical reference.

### Discontinuous Trajectories

Some envs are discontinuous by design — e.g. a main agent delegating to a sub-agent and getting back only a summarized result, not the sub-agent's whole conversation. Best-effort interleaving handles this naturally: each agent's contiguous turns merge, the handoff starts a new sample. The trainer never sees fabricated extension where there is none.

## Rollout Prefix Replay

Rollout prefix replay starts a configured fraction of new task groups from a prefix (and optional sandbox checkpoint) emitted by a recent rollout, rather than from scratch. Pre-fork tokens are conditioned on with `loss_mask = 0` and stripped of `weight_versions`, so only the post-fork continuation contributes to loss and staleness.

### Configuration

`prefix_replay` is a `Live()` field on both `[orchestrator.train]` (default inherited by all sources) and `[[orchestrator.train.source]]` (per-env override). Set a single float to match any tag, a `{tag = ratio}` map, or a per-tag table customizing `group`, `rollout`, and `position` selection (ratios sum to `<= 1.0`; `0.0` / `{}` disables):

```toml
# Shorthand (uses defaults: group="abs_adv", rollout="abs_adv", position="uniform"):
# [orchestrator.train]
# prefix_replay = { post_compaction = 0.20, end_of_rollout = 0.10 }

# Or per-tag tables with tailored heuristics:
[orchestrator.train.prefix_replay.post_compaction]
ratio = 0.20
group = "abs_adv"     # "abs_adv" | "variance" | "uniform" | "inv_pass_rate"
rollout = "adv_sq"    # "abs_adv" | "adv_sq" | "uniform" | "best" | "worst"
position = "uniform"  # "uniform" | "early" | "late" | "first" | "last"

[orchestrator.train.prefix_replay.end_of_rollout]
ratio = 0.10
group = "abs_adv"
rollout = "abs_adv"   # exact 50/50 pass/fail on binary groups (avoids sycophantic flipping)
position = "last"
user_message = "Check your work again to make sure."
# Or pass a list of prompts to sample uniformly per forked group:
# user_message = [
#   "Check your work again to make sure.",
#   "Double-check edge cases and verify your final answer.",
# ]

[[orchestrator.train.source]]
name = "scaleswe"
ratio = 0.6
env.taskset.id = "scaleswe"
env.agent.harness.id = "bash"

[[orchestrator.train.source]]
name = "terminal"
ratio = 0.3
env.taskset.id = "terminal-bench"
env.agent.harness.id = "bash"
prefix_replay = { post_compaction = 0.15 }  # per-env override

[[orchestrator.train.source]]
name = "math"
ratio = 0.1
env.taskset.id = "math"
prefix_replay = 0.0  # disabled
```

### Selection & Lifecycle

- **Per-env draw**: `TrainSource` picks the env using configured env `ratio`s first, then draws once from that env's tag probabilities (remainder draws a fresh task), so one env's forks never starve another.
- **Immediate latest pool**: candidates are forkable as soon as a group finishes; idle leftovers older than one completed step are evicted on step advance.
- **Heuristics**:
  - *Group* (across mixed groups, without replacement): `abs_adv` (default, weighted by $\sigma = \sqrt{\text{Var}(r)}$), `variance` ($\text{Var}(r)$), `uniform`, or `inv_pass_rate` ($1/\bar{r}$, favors harder tasks). Non-positive zero-variance fresh groups (`depth == 0`) serve as uniform backfill.
  - *Rollout* (within a group): `abs_adv` (default, $|r_i - \bar{r}|$ — exact 50/50 pass/fail on binary groups), `adv_sq` ($(r_i - \bar{r})^2$ — picks rare passes on hard tasks and rare fails on `pass^k` tail tasks), `uniform`, `best`, or `worst`.
  - *Position* (within a rollout emitting multiple matching points): `uniform` (default), `early`, `late` (linearly weighted), `first`, or `last`. Unchosen positions' `.restore` files are retired immediately.
- **Deep forking with natural stopping**: forked groups with mixed rewards can fork again across steps without a `max_depth` cap. `EnvWorker` strips inherited `prime_rl.fork_points` on restore so prefixes strictly advance, uniform-positive groups are always skipped, and forked branches (`depth > 0`) that collapse to zero reward variance stop automatically.
- **Curriculum & snapshot GC**: forked groups skip difficulty-pool sampler updates (`observe_sampler=False`). Emitted sandbox snapshots register in `SnapshotLedger.orphan`, stay pinned via `held_ids` while live, and are swept outside `sink_lock`.

### Emitting & Consuming Fork Points

Tags are arbitrary env-defined strings. Append plain JSON dicts to `trace.info["prime_rl.fork_points"]` (no `prime_rl` import required) or use `prime_rl.env.fork.emit_fork_point`:

- **Stateful sandbox (`verifiers.v1.restore`, e.g. `post_compaction`)**: attach `{"tag": "post_compaction", "restore": restore_point, "prefix_nodes": ckpt.node}`. `EnvWorker` spills `"restore"` to `<output_dir>/prefix_replay/<id>.restore`, preserves all snapshots for `SnapshotLedger` GC, restores `RunSlot(task, restore=...)` with fresh episode/trace IDs per sibling, and masks pre-fork nodes automatically.
- **End-of-rollout reflection (`end_of_rollout` + `user_message`)**: configuring an `end_of_rollout` tag in `prefix_replay` automatically sets `agent.checkpoint.end_of_rollout = true` on policy agents (unless explicitly set otherwise). `verifiers` captures a pinned idle checkpoint at clean completion (memory snapshot on stateful sandboxes, trace-only on stateless chat harnesses), and `EnvWorker` stamps the tag's `user_message` (a fixed string or sampled from a list per forked group) into `checkpoint.session["resume_messages"]` so `Rollout.restore()` continues via `Harness.resume(...)`. For custom message-only envs emitting `messages` without `restore`, `EnvWorker` appends `user_message` onto `current_fork_point().messages`; call `acknowledge_fork_point()` (or set `trace.info["prime_rl.fork_applied"] = True`) after seeding the conversation.
- **Conditional verifier**: `current_fork_point()` (including `.tag`, `.user_message`, and `.metadata`) stays bound through `run_slot()`, so an env can switch or augment its scorer on forked rollouts (e.g. grading a self-verification turn). Since GRPO advantages are computed within each forked group, all $G$ siblings share the new verifier cleanly.
