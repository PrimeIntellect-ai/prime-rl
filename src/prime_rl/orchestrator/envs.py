"""Clients for each source's env worker pool replicas.

Each source has its own env configuration and one or more pool replicas
(``OrchestratorConfig.env_worker_pool_replicas``; one per inference node on multi-node
runs). The orchestrator routes to the least-loaded replica; its broker dispatches to
the least-busy worker. A source's ``serve.address`` instead names one external pool.

The orchestrator owns task selection and loads the dataset once. Requests carry
``task_data``; each worker validates it into the taskset's declared ``TaskData`` type
and executes it through its own Verifiers env. Workers do not load the dataset.

The pool returns the head of one ``Episode`` per run request (``prime_rl.env.heads``):
its workers keep the episode itself and its training samples.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Generic, TypeVar

import verifiers.v1 as vf
from renderers import RendererConfig

from prime_rl.configs.blocks.algorithm import FrozenModelConfig
from prime_rl.configs.blocks.length_penalty import LengthPenaltyConfig
from prime_rl.configs.components.env_worker_pool import env_worker_pool_key
from prime_rl.configs.components.orchestrator.sources import (
    EnvConfig,
    EvalSourceConfig,
    TrainRegimeConfig,
    TrainSourceConfig,
)
from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.env import EnvClient
from prime_rl.env.heads import EpisodeHead
from prime_rl.env.types import RecordRequest, RestoreRef, TrainRequest
from prime_rl.orchestrator.algo import Algorithm, build_algorithm
from prime_rl.orchestrator.clients import InferenceClient, connect_frozen_client
from prime_rl.orchestrator.utils import trim_process_memory
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import env_address_file

# Pool replicas start concurrently with the orchestrator. Health checks reach the
# broker; a reply does not establish worker readiness.
ENV_WORKER_POOL_STARTUP_TIMEOUT = 600.0

SAVE_REPLY_SECONDS = 600.0
"""Seconds a replica gets past the save timeout to write its restore files and reply.
Restore files with top-k logprobs take minutes to write. A replica that misses this
budget loses all its restore points, so the budget is generous. It delays a save
only when a replica hangs."""


async def wait_for_address(path: Path, timeout: float) -> str:
    """The address a launcher-managed env worker pool published, polling for the file the
    broker writes once it has bound (it starts concurrently with this process)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if address := path.read_text().strip():
                return address
        except FileNotFoundError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"env worker pool never published its address to {path} within {timeout}s")
        await asyncio.sleep(0.5)


class Env:
    """Client onto a v1 env worker pool. The orchestrator owns the taskset (loaded once,
    client-side); the pool's workers own agent/harness execution."""

    def __init__(self, config: EnvConfig, address: str | None, address_files: list[Path]):
        self.config = config
        self.address = address
        self.address_files = address_files
        """Where the replicas of a launcher-managed pool publish their addresses; read
        when ``address`` is None."""
        self.sampling = vf.SamplingConfig()
        self.num_tasks: int | None = 0
        """Task count; ``None`` means the selected tasks never end."""
        self.tasks: Iterator[vf.Task] | None = None
        """The env's selected tasks (``select``), client-side, set at
        ``start()``. A bounded selection is materialized (``num_tasks`` is its count)
        and iterated from there; an unbounded one streams off the taskset. Consumed once — by ``TrainSource`` (train) or
        ``EvalEnv.start`` (eval)."""
        self._env_clients: list[EnvClient] = []
        self._in_flight: list[int] = []
        """Runs in flight per replica, to route each run to the least loaded one."""
        self.orphan_snapshots: list[dict] = []
        self.late_restores: list[RestoreRef] = []
        self.save_skipped: Counter[str] = Counter()
        """Why running rollouts took no restore point at the last ``save``, counted."""
        """Restore points of replicas that answered a ``save`` after its timeout: nothing
        resumes from them, so their owner deletes their snapshots and files."""
        self._late_saves: set[asyncio.Task] = set()

    @property
    def name(self) -> str:
        return self.config.resolved_name

    @property
    def env_clients(self) -> list[EnvClient]:
        if not self._env_clients:
            raise RuntimeError(f"Env {self.name} not started — call start() first.")
        return self._env_clients

    async def _connect(self) -> None:
        if self.address is not None:
            addresses = [self.address]
        else:
            addresses = await asyncio.gather(
                *(wait_for_address(path, timeout=ENV_WORKER_POOL_STARTUP_TIMEOUT) for path in self.address_files)
            )
        get_logger().debug(f"Connecting {self.name} to env worker pools {addresses}")
        self._env_clients = [EnvClient(address=address, defer_live=True) for address in addresses]
        self._in_flight = [0] * len(addresses)
        # The pools may still be coming up (the launcher spawns them concurrently with
        # the orchestrator), so poll until they answer.
        await asyncio.gather(
            *(client.wait_for_pool_startup(timeout=ENV_WORKER_POOL_STARTUP_TIMEOUT) for client in self.env_clients)
        )

    async def _load_tasks(self) -> None:
        taskset = vf.load_taskset(self.config.env.taskset).select(self.config.select)
        if taskset.bounded:
            # Materialize off the event loop — iterating may pull a dataset.
            materialized = await asyncio.to_thread(lambda: list(taskset))
            self.tasks = iter(materialized)
            self.num_tasks = len(materialized)
        else:
            self.tasks = iter(taskset)
            self.num_tasks = None

    async def _setup(self) -> None:
        await self._connect()
        await self._load_tasks()

    async def start(self) -> None:
        """Connect to the env worker pool's replicas and load the taskset client-side."""
        t0 = time.perf_counter()
        await self._setup()
        num_tasks = self.num_tasks if self.num_tasks is not None else "infinite"
        get_logger().info(f"Env {self.name} ready in {format_time(time.perf_counter() - t0)} (num_tasks={num_tasks})")

    def sampling_at(self, step: int, regime: str | None = None) -> vf.SamplingConfig:
        """The sampling for work dispatched at ``step`` (optionally under ``regime``)."""
        return self.sampling

    async def run(
        self,
        client: vf.ClientConfig,
        model_name: str,
        sampling: vf.SamplingConfig,
        cache_salt: str | None,
        task_data: dict,
        on_delta: Callable[[dict], None] | None = None,
        run: vf.RunInfo | None = None,
        record: RecordRequest | None = None,
        live: bool = True,
        group_id: str | None = None,
        restore: str | None = None,
        request_id: str | None = None,
    ) -> EpisodeHead:
        """Run and return the head of the episode, holding its record when ``record`` asks
        for it. ``on_delta`` sees each delta of the env worker pool's stream — a turn or a
        phase change of one of the episode's traces, or only its progress without ``live`` —
        as it lands. ``restore`` is the path of a restore file (``save``): the run continues
        that rollout. ``request_id`` names the run in what ``save`` returns. The run goes to
        the replica with the fewest runs in flight. A train run's worker keeps its training
        samples."""
        if cache_salt is not None:
            sampling = sampling.model_copy(update={"cache_salt": cache_salt})
        replica = min(range(len(self.env_clients)), key=self._in_flight.__getitem__)
        self._in_flight[replica] += 1
        try:
            return await self.env_clients[replica].run(
                task_data=task_data,
                client=client,
                model=model_name,
                sampling=sampling,
                on_delta=on_delta,
                train=self.train_request(),
                run=run,
                record=record,
                live=live,
                env_name=self.name,
                group_id=group_id,
                restore=restore,
                request_id=request_id,
            )
        finally:
            self._in_flight[replica] -= 1

    def train_request(self) -> TrainRequest | None:
        """What a train run's worker needs to keep its samples; None for eval."""
        return None

    async def save(self, directory: str, timeout: float) -> dict[str, RestoreRef]:
        """Take a memory checkpoint of every rollout running on every replica, each
        written as a restore file under ``directory``. Each rollout gets ``timeout``
        seconds for its memory checkpoint; one that takes longer starts over. Returns
        the restore points by the ``request_id`` of their run; the caller owns their
        snapshots. A replica that fails contributes nothing, and neither does one that
        does not reply within ``SAVE_REPLY_SECONDS`` after the timeout: what it returns
        later lands in ``late_restores``."""
        saves = [asyncio.create_task(client.save(directory, timeout)) for client in self.env_clients]
        done, pending = await asyncio.wait(saves, timeout=timeout + SAVE_REPLY_SECONDS)
        restores: dict[str, RestoreRef] = {}
        self.save_skipped = Counter()
        for save in done:
            if save.exception() is not None:
                get_logger().warning(f"Saving the running rollouts of {self.name} failed: {save.exception()!r}")
            else:
                self.orphan_snapshots.extend(save.result().orphans)
                restores |= save.result().restores
                self.save_skipped.update(save.result().skipped)
        for save in pending:
            self._late_saves.add(save)
            save.add_done_callback(self._collect_late_save)
        if pending:
            get_logger().warning(
                f"{len(pending)} of {len(saves)} replicas of {self.name} did not save their running rollouts "
                f"within {timeout + SAVE_REPLY_SECONDS:.0f}s; those rollouts start over on resume"
            )
        return restores

    async def release(self) -> None:
        """Let the rollouts that ``save`` holds at their restore points go on. A replica
        that does not answer releases its rollouts by itself after two minutes."""
        results = await asyncio.gather(*(client.release() for client in self.env_clients), return_exceptions=True)
        failed = [result for result in results if isinstance(result, BaseException)]
        if failed:
            get_logger().warning(
                f"{len(failed)} of {len(results)} replicas of {self.name} did not release their saved rollouts: "
                f"{failed[0]!r}"
            )

    def _collect_late_save(self, save: asyncio.Task) -> None:
        self._late_saves.discard(save)
        if not save.cancelled() and save.exception() is None:
            self.orphan_snapshots.extend(save.result().orphans)
            self.late_restores.extend(save.result().restores.values())

    async def discard(self, snapshots: list[dict]) -> list[str]:
        """Delete snapshots this run owns; returns the ids of the deleted."""
        return await self.env_clients[0].discard(snapshots)


class TrainEnv(Env):
    config: TrainSourceConfig

    def __init__(
        self,
        config: TrainSourceConfig,
        address: str | None,
        address_files: list[Path],
        clients: InferenceClient,
        renderer_config: RendererConfig | None,
        algorithm: Algorithm,
    ):
        super().__init__(config, address, address_files)
        # Train rollouts are generated from `clients`: the policy, or the frozen
        # `algo.rollout_model` connected in setup() with the renderer (token-in/out) client.
        self.clients = clients
        self.renderer_config = renderer_config
        self.connected: InferenceClient | None = None
        self.algorithm = algorithm
        self.uses_live_policy = config.algo.rollout_model == "policy"
        self.sampling = self.build_sampling(config)
        # Sampling by the first step it applies to; live updates add entries.
        self.sampling_by_step: dict[int, vf.SamplingConfig] = {0: self.sampling}
        self.regime_sampling_by_step: dict[int, dict[str, vf.SamplingConfig]] = {
            0: self.build_regime_sampling(config, self.sampling)
        }
        self._regimes_by_name: dict[str, TrainRegimeConfig] = {r.name: r for r in config.regime}
        # Truncated policy sampling must ship the sampling masks the trainer replays.
        self.requires_sampling_masks = config.sampling.truncates_distribution() and self.uses_live_policy
        self.requires_sampler_logprobs = config.sampling.logprobs is not None and self.uses_live_policy

    def train_request(self) -> TrainRequest:
        return TrainRequest(algo=self.config.algo.model_dump(mode="json"))

    def build_sampling(self, config: TrainSourceConfig) -> vf.SamplingConfig:
        return vf.SamplingConfig(
            **config.sampling.model_dump(exclude_none=True, exclude={"logprobs"}),
            # Only policy rollouts need sampling logprobs for importance ratios.
            logprobs=(config.sampling.logprobs or True) if self.uses_live_policy else None,
        )

    @staticmethod
    def build_regime_sampling(config: TrainSourceConfig, base: vf.SamplingConfig) -> dict[str, vf.SamplingConfig]:
        resolved: dict[str, vf.SamplingConfig] = {}
        for regime in config.regime:
            if regime.sampling is None:
                resolved[regime.name] = base
            else:
                merged = vf.merge_defaults(base, regime.sampling.model_dump(exclude_unset=True))
                resolved[regime.name] = vf.SamplingConfig.model_validate(merged)
        return resolved

    def sampling_at(self, step: int, regime: str | None = None) -> vf.SamplingConfig:
        start = max(s for s in self.sampling_by_step if s <= step)
        base = self.sampling_by_step[start]
        if regime is None:
            return base
        return self.regime_sampling_by_step.get(start, {}).get(regime, base)

    def regime_length_penalty(self, regime: str | None) -> tuple[bool, LengthPenaltyConfig | None]:
        """Return ``(has_override, length_penalty)`` for groups drawn under ``regime``.
        When ``has_override`` is False, the env's default algorithm length penalty applies."""
        if regime is None:
            return False, None
        cfg = self._regimes_by_name.get(regime)
        if cfg is None:
            return False, None
        if cfg.disable_length_penalty:
            return True, None
        if cfg.length_penalty is not None:
            return True, cfg.length_penalty
        return False, None

    def reconfigure(self, config: TrainSourceConfig, step: int) -> None:
        """Adopt this source's new config. Its sampling applies to work dispatched from
        ``step`` on; earlier groups keep sampling, and train, with the old settings. Its
        algorithm's length penalty applies to every group scored from now on, including
        groups that started before the update."""
        regime_sampling_changed = [(r.name, r.sampling) for r in config.regime] != [
            (r.name, r.sampling) for r in self.config.regime
        ]
        if config.sampling != self.config.sampling or regime_sampling_changed:
            self.sampling = self.build_sampling(config)
            self.sampling_by_step[step] = self.sampling
            self.regime_sampling_by_step[step] = self.build_regime_sampling(config, self.sampling)
        if config.algo != self.config.algo:
            self.algorithm.reconfigure(config.algo)
        self._regimes_by_name = {r.name: r for r in config.regime}
        self.config = config

    async def setup(self) -> None:
        async def connect_source() -> None:
            source = self.config.algo.rollout_model
            if isinstance(source, FrozenModelConfig):
                self.connected = await connect_frozen_client(source, renderer_config=self.renderer_config)
                self.clients = self.connected

        await asyncio.gather(connect_source(), self.algorithm.setup())

    async def aclose(self) -> None:
        for clients in (self.connected, self.algorithm.connected):
            if clients is not None:
                await clients.aclose()


class EvalEnv(Env):
    config: EvalSourceConfig
    defer_worker: bool = False

    def __init__(self, config: EvalSourceConfig, address: str | None, address_files: list[Path]):
        super().__init__(config, address, address_files)
        self.sampling = config.sampling
        self.examples: list[vf.Task] = []

    async def _setup(self) -> None:
        if self.defer_worker:
            await self._load_tasks()
            return
        await super()._setup()

    async def start(self) -> None:
        await super().start()
        if self.num_tasks is None:
            raise ValueError(f"Eval env {self.name} has an infinite taskset — set select.limit to bound it")
        # A fixed eval set, pulled off the tasks once and reused every epoch.
        self.examples = list(self.tasks)


EnvT = TypeVar("EnvT", bound=Env)


def with_peer_addresses(addresses: dict[tuple[str, str], str | None]) -> dict[tuple[str, str], str | None]:
    """``addresses`` with the pools an external orchestrator runs: ``PRL_ENV_ADDRESSES``, a JSON
    object of ``env_worker_pool_key`` to the address its pool listens on. A source's own
    ``serve.address`` wins; a source with neither waits on its address file as before."""
    raw = os.environ.get("PRL_ENV_ADDRESSES")
    if not raw:
        return addresses
    peers = json.loads(raw)
    keys = {env_worker_pool_key(split, name): (split, name) for split, name in addresses}
    if unknown := sorted(set(peers) - set(keys)):
        raise ValueError(f"PRL_ENV_ADDRESSES names no source of this run: {unknown}")
    return {
        key: address if address is not None else peers.get(env_worker_pool_key(*key))
        for key, address in addresses.items()
    }


def replica_address_files(config_dir: Path, split: str, name: str, replicas: int | None) -> list[Path]:
    if replicas is None:
        return [env_address_file(config_dir, split, name)]
    return [env_address_file(config_dir, split, name, replica) for replica in range(replicas)]


class Envs(Generic[EnvT]):
    """Base container for a set of Env instances."""

    _envs: dict[str, EnvT]

    @property
    def names(self) -> list[str]:
        return list(self._envs.keys())

    @property
    def configs(self) -> list[EnvConfig]:
        return [env.config for env in self._envs.values()]

    def get(self, name: str) -> EnvT:
        return self._envs[name]

    def __iter__(self) -> Iterator[EnvT]:
        return iter(self._envs.values())

    def __len__(self) -> int:
        return len(self._envs)

    async def start(self) -> None:
        """Connect to all env worker pools in parallel — every address is known up front,
        so there's nothing to serialize on."""
        # When several env.start()s load_dataset() concurrently, datasets' parallel arrow read
        # (tqdm thread_map) races in ensure_lock's `del tqdm_class._lock` and crashes with
        # `AttributeError: type object 'tqdm' has no attribute '_lock'`. Pre-seed the lock so it
        # isn't created-and-deleted per call.
        from datasets.utils import tqdm as hf_tqdm

        hf_tqdm.set_lock(hf_tqdm.get_lock())
        await asyncio.gather(*(env.start() for env in self))


class TrainEnvs(Envs[TrainEnv], Reconfigurable):
    """Collection of training environments, each with its runtime
    :class:`Algorithm`, built from the env's resolved algorithm config."""

    def __init__(
        self,
        configs: Sequence[TrainSourceConfig],
        addresses: dict[tuple[str, str], str | None],
        config_dir: Path,
        *,
        clients,
        renderer_config=None,
        replicas: int | None = None,
    ):
        self._envs: dict[str, TrainEnv] = {}
        for config in configs:
            get_logger().info(f"Initializing {config.algo.type} algorithm for {config.resolved_name}")
            env = TrainEnv(
                config,
                addresses[("train", config.resolved_name)],
                replica_address_files(config_dir, "train", config.resolved_name, replicas),
                clients,
                renderer_config,
                build_algorithm(config.algo, clients),
            )
            self._envs[env.name] = env

    def reconfigure(self, update: ConfigUpdate) -> None:
        """Every env adopts its source's applied config, so ``env.config`` is never stale."""
        for config in update.config.train.source:
            self.get(config.resolved_name).reconfigure(config, update.step)


PoolLauncher = Callable[[set[str]], None]


class EvalEnvs(Envs[EvalEnv]):
    """Collection of evaluation environments."""

    async def connect_loaded(self, needed: set[str]) -> None:
        """Connect sources still owed work after a standalone resume."""
        await asyncio.gather(*(env._connect() for env in self if env.name in needed))

    def __init__(
        self,
        configs: Sequence[EvalSourceConfig],
        addresses: dict[tuple[str, str], str | None],
        config_dir: Path,
        replicas: int | None = None,
    ):
        self._envs: dict[str, EvalEnv] = {}
        for config in configs:
            name = config.resolved_name
            files = replica_address_files(config_dir, "eval", name, replicas)
            env = EvalEnv(config, addresses[("eval", name)], files)
            self._envs[env.name] = env

    async def start(self) -> None:
        await super().start()
        if self:
            # The loader threads have released any unselected rows. Give
            # their unused heap pages back before the first rollout.
            await asyncio.to_thread(trim_process_memory)
