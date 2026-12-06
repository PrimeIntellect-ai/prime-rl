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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, TypeVar

import verifiers.v1 as vf
from renderers import RendererConfig

from prime_rl.configs.blocks.algorithm import FrozenModelConfig
from prime_rl.configs.components.env_worker_pool import env_worker_pool_key
from prime_rl.configs.components.orchestrator.sources import EnvConfig, EvalSourceConfig, TrainSourceConfig
from prime_rl.control.types import ConfigUpdate, Reconfigurable
from prime_rl.env import EnvClient
from prime_rl.env.heads import EpisodeHead
from prime_rl.env.types import (
    SKIP_CLOSED,
    SKIP_FINISHED,
    SKIP_NOT_READY,
    RecordRequest,
    RestoreRef,
    TrainRequest,
)
from prime_rl.orchestrator.algo import Algorithm, build_algorithm
from prime_rl.orchestrator.clients import InferenceClient, connect_frozen_client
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

CLOSE_SAVE_SECONDS = 10.0
"""Seconds a replica gets to confirm that it closed a listed save. One that does not may
still start memory checkpoints, so the save takes none of its restore points."""


def missed_category(reason: str) -> str:
    """Why a run listed in a save has no restore point, as one of the coverage counts of a
    rollout checkpoint: it finished first, the save closed before its turn, it could not
    take a memory checkpoint yet when the save closed, or it cannot take one at all."""
    if reason == SKIP_FINISHED:
        return "finished"
    if reason == SKIP_CLOSED:
        return "deadline"
    if reason.startswith(SKIP_NOT_READY):
        return "not_ready"
    return "unsaveable"


@dataclass
class ListedSave:
    """A save of listed runs (`Env.start_save`) on each replica of an env."""

    save_id: str
    timeout: float
    runs: list[list[str]]
    """The listed runs each replica holds."""
    tasks: list[asyncio.Task | None]
    """Each replica's save, None where it holds no listed run."""
    unconfirmed: set[int] = field(default_factory=set)
    """The replicas that did not confirm the close."""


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
        self._replica_of: dict[str, int] = {}
        """The replica each run in flight with a ``request_id`` runs on."""
        self._listed: ListedSave | None = None
        self.save_missed: Counter[str] = Counter()
        """The runs the last listed save took no restore point for, by ``missed_category``,
        and ``no_reply`` for those of replicas that gave it none."""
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

    async def start(self) -> None:
        """Connect to the env worker pool's replicas and load the taskset client-side."""
        t0 = time.perf_counter()
        if self.address is not None:
            addresses = [self.address]
        else:
            addresses = await asyncio.gather(
                *(wait_for_address(path, timeout=ENV_WORKER_POOL_STARTUP_TIMEOUT) for path in self.address_files)
            )
        get_logger().debug(f"Connecting {self.name} to env worker pools {addresses}")
        self._env_clients = [EnvClient(address=address) for address in addresses]
        self._in_flight = [0] * len(addresses)
        # The pools may still be coming up (the launcher spawns them concurrently with
        # the orchestrator), so poll until they answer.
        await asyncio.gather(
            *(client.wait_for_pool_startup(timeout=ENV_WORKER_POOL_STARTUP_TIMEOUT) for client in self.env_clients)
        )
        taskset = vf.load_taskset(self.config.env.taskset).select(self.config.select)
        if taskset.bounded:
            # Materialize off the event loop — iterating may pull a dataset.
            materialized = await asyncio.to_thread(lambda: list(taskset))
            self.tasks = iter(materialized)
            self.num_tasks = len(materialized)
        else:
            self.tasks = iter(taskset)
            self.num_tasks = None
        num_tasks = self.num_tasks if self.num_tasks is not None else "infinite"
        get_logger().info(f"Env {self.name} ready in {format_time(time.perf_counter() - t0)} (num_tasks={num_tasks})")

    def sampling_at(self, step: int) -> vf.SamplingConfig:
        """The sampling for work dispatched at ``step``."""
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
        if request_id is not None:
            self._replica_of[request_id] = replica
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
            if request_id is not None:
                self._replica_of.pop(request_id, None)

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

    def start_save(self, directory: str, save_id: str, request_ids: list[str], timeout: float) -> None:
        """Have each replica take a memory checkpoint of the listed runs it holds, each
        written as a restore file under ``directory`` (``EnvClient.save`` with
        ``request_ids``). The replicas save in the background until ``close_save``; each
        hold ends when the worker assembles its episode's restore point. A listed run that
        runs on no replica now finished before."""
        runs: list[list[str]] = [[] for _ in self.env_clients]
        for request_id in request_ids:
            if (replica := self._replica_of.get(request_id)) is not None:
                runs[replica].append(request_id)
        tasks = [
            asyncio.create_task(client.save(directory, timeout, save_id, held)) if held else None
            for client, held in zip(self.env_clients, runs)
        ]
        self._listed = ListedSave(save_id=save_id, timeout=timeout, runs=runs, tasks=tasks)
        self.save_skipped = Counter()
        self.save_missed = Counter({"finished": len(request_ids) - sum(map(len, runs))})

    @property
    def save_tasks(self) -> list[asyncio.Task]:
        """Each replica's answer to the listed save."""
        return [task for task in self._listed.tasks if task is not None] if self._listed is not None else []

    async def close_save(self) -> None:
        """Close the listed save on the replicas that did not answer it yet: once this
        returns, none of them starts a memory checkpoint for it. A replica that does not
        confirm within ``CLOSE_SAVE_SECONDS`` gives the save no restore points."""
        listed = self._listed
        if listed is None:
            return
        waiting = [replica for replica, task in enumerate(listed.tasks) if task is not None and not task.done()]
        results = await asyncio.gather(
            *(self.env_clients[replica].close_save(listed.save_id, timeout=CLOSE_SAVE_SECONDS) for replica in waiting),
            return_exceptions=True,
        )
        for replica, result in zip(waiting, results):
            # One that answered meanwhile started no memory checkpoint after its answer.
            if isinstance(result, BaseException) and not listed.tasks[replica].done():
                listed.unconfirmed.add(replica)
                get_logger().warning(
                    f"Replica {replica} of {self.name} did not confirm that it closed its save ({result!r}); "
                    f"its {len(listed.runs[replica])} listed rollouts start over on resume"
                )

    async def finish_save(self) -> dict[str, RestoreRef]:
        """The restore points of the listed save, by the ``request_id`` of their run, once
        it is closed or every replica answered. A replica that confirmed the close gets
        the save's timeout plus ``SAVE_REPLY_SECONDS`` to answer. What it returns later,
        and what one that did not confirm returns, lands in ``late_restores``."""
        listed, self._listed = self._listed, None
        if listed is None:
            return {}
        waiting = [
            task
            for replica, task in enumerate(listed.tasks)
            if task is not None and not task.done() and replica not in listed.unconfirmed
        ]
        if waiting:
            await asyncio.wait(waiting, timeout=listed.timeout + SAVE_REPLY_SECONDS)
        restores: dict[str, RestoreRef] = {}
        for replica, task in enumerate(listed.tasks):
            if task is None:
                continue
            runs = listed.runs[replica]
            if replica in listed.unconfirmed or not task.done():
                self._late_saves.add(task)
                task.add_done_callback(self._collect_late_save)
                self.save_missed["no_reply"] += len(runs)
            elif task.exception() is not None:
                get_logger().warning(f"Saving the running rollouts of {self.name} failed: {task.exception()!r}")
                self.save_missed["no_reply"] += len(runs)
            else:
                reply = task.result()
                self.orphan_snapshots.extend(reply.orphans)
                restores |= reply.restores
                self.save_skipped.update(reply.skipped)
                self.save_missed.update(missed_category(reason) for reason in reply.skipped)
                # A listed run its replica no longer held when it answered finished first.
                self.save_missed["finished"] += len(runs) - len(reply.restores) - len(reply.skipped)
        if listed.unconfirmed or any(task is not None and not task.done() for task in listed.tasks):
            get_logger().warning(
                f"{self.save_missed['no_reply']} listed rollouts of {self.name} took no restore point: "
                "their replica did not confirm the close or did not answer in time"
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

    def sampling_at(self, step: int) -> vf.SamplingConfig:
        return self.sampling_by_step[max(start for start in self.sampling_by_step if start <= step)]

    def reconfigure(self, config: TrainSourceConfig, step: int) -> None:
        """Adopt this source's new config. Its sampling applies to work dispatched from
        ``step`` on; earlier groups keep sampling, and train, with the old settings. Its
        algorithm's length penalty applies to every group scored from now on, including
        groups that started before the update."""
        if config.sampling != self.config.sampling:
            self.sampling = self.build_sampling(config)
            self.sampling_by_step[step] = self.sampling
        if config.algo != self.config.algo:
            self.algorithm.reconfigure(config.algo)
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

    def __init__(self, config: EvalSourceConfig, address: str | None, address_files: list[Path]):
        super().__init__(config, address, address_files)
        self.sampling = config.sampling
        self.examples: list[vf.Task] = []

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


class EvalEnvs(Envs[EvalEnv]):
    """Collection of evaluation environments."""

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
