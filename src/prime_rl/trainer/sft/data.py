import itertools
import json
from pathlib import Path
from typing import Any, Callable, Literal, cast

import numpy as np
import torch
from datasets import Dataset, load_dataset
from renderers import AutoRendererConfig, RendererConfig, merge_chat_template_kwargs
from renderers.base import RenderedTrainingSample, Renderer, build_training_sample, create_renderer
from torch import Tensor
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.components.trainer.data import LossMaskConfig, SFTColumnsConfig, SFTDataConfig
from prime_rl.trainer.data import (
    Sample,
    StatefulIterableDataset,
    due,
    get_dataset_state,
    load_dataloader_state,
    mixture_changed,
    with_workers,
)
from prime_rl.trainer.vlm import ProcessImages, load_image_part
from prime_rl.utils.chat_template import deserialize_tool_calls, normalize_messages
from prime_rl.utils.logger import get_logger


class FakeSource:
    """Synthetic token sequences. The ``k``-th sample comes from a generator seeded by ``(seed, k)``, so any sample
    can be drawn on its own."""

    size = None

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        name: str = "fake",
        length: Literal["fixed", "variable"] = "fixed",
        input_ids: Literal["increasing", "random"] = "increasing",
        seed: int = 0,
    ):
        self.name = name
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.length = length
        self.input_ids = input_ids
        self.seed = seed

    def sample(self, k: int) -> Sample:
        rng = np.random.default_rng([self.seed, k])
        seq_len = int(rng.integers(1, self.seq_len)) if self.length == "variable" else self.seq_len
        if self.input_ids == "random":
            input_ids = rng.integers(0, self.vocab_size, seq_len + 1, dtype=np.int64)
        else:
            input_ids = np.full(seq_len + 1, k, dtype=np.int64)
        return {
            "input_ids": input_ids[:-1],
            "target_ids": input_ids[1:],
            "position_ids": np.arange(seq_len),
            "loss_mask": np.ones(seq_len, dtype=bool),
            "seq_lens": [seq_len],
            "mm_kwargs": None,
            "mm_token_type_ids": None,
        }


def _drop_null_fields(value: Any, path: tuple[str, ...] = ()) -> Any:
    """Recursively strip ``None``-valued keys from dict structures.

    PyArrow's JSON loader unifies schemas across rows, so heterogeneous
    OAI content blocks (text vs image_url) end up with all union keys
    filled with ``None`` where absent. That confuses permissive
    content-type predicates inside renderers (e.g. ``"image_url" in item``
    returns ``True`` even when the value is null). Strip the noise before
    handing messages off to the renderer. Tool-call arguments are opaque
    JSON payloads, so preserve their null values.
    """
    if path[-3:] == ("tool_calls", "function", "arguments"):
        return value
    if isinstance(value, dict):
        return {k: _drop_null_fields(v, (*path, k)) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_null_fields(v, path) for v in value]
    return value


def _expand_images(sample: RenderedTrainingSample, lengths: list[int]) -> tuple[np.ndarray, ...]:
    """Repeat the token of the ``i``-th image ``lengths[i]`` times.

    Returns the token ids, the loss mask, which tokens belong to an image, and where each image ends."""
    offsets = [media.offset for media in sample.media]
    repeats = np.ones(len(sample.token_ids), dtype=np.int64)
    repeats[offsets] = lengths
    is_image = np.zeros(len(sample.token_ids), dtype=np.int64)
    is_image[offsets] = 1
    columns = (np.repeat(column, repeats) for column in (sample.token_ids, sample.loss_mask, is_image))
    return *columns, np.cumsum(repeats)[offsets]


class RendererResolver:
    """Picks the renderer for a dataset row.

    ``columns`` maps renderer fields to dataset columns; a row's non-null
    values override the configured renderer's fields, validated as
    chat-template kwargs. Renderer configs are frozen, so renderers are cached
    per config and rows that resolve to the same config share one instance.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        config: RendererConfig,
        columns: dict[str, str] | None = None,
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.columns = SFTColumnsConfig().renderer if columns is None else columns
        self.renderers: dict[RendererConfig, Renderer] = {}

    def resolve_config(self, example: dict) -> RendererConfig:
        kwargs = {field: example[column] for field, column in self.columns.items() if example.get(column) is not None}
        if not kwargs:
            return self.config
        if isinstance(self.config, AutoRendererConfig):
            raise ValueError(
                f"Per-sample renderer arguments {sorted(kwargs)} require a typed renderer config "
                "(e.g. [renderer] name = 'qwen3.8'), not renderer.name = 'auto'"
            )
        return merge_chat_template_kwargs(self.config, kwargs)

    def __call__(self, example: dict) -> Renderer:
        config = self.resolve_config(example)
        renderer = self.renderers.get(config)
        if renderer is None:
            renderer = create_renderer(self.tokenizer, config)
            if not getattr(renderer, "is_prefix_stable", False):
                get_logger().warning(
                    f"SFT renderer {type(renderer).__name__} does not guarantee prefix stability. "
                    "SFT renders each conversation once to produce one training sample; "
                    "it does not expand N assistant turns into N samples. Depending on the template, "
                    "reasoning from earlier turns may be omitted from the training sample."
                )
            self.renderers[config] = renderer
        return renderer


class HFSource:
    """Rows of a HF dataset with prompt/completion or messages columns, rendered into samples. The ``k``-th sample is
    row ``k % size`` of pass ``k // size``, each pass in its own seeded order."""

    def __init__(
        self,
        dataset: Dataset,
        renderers: Callable[[dict], Renderer],
        name: str = "train",
        shuffle: bool = True,
        seed: int = 0,
        seq_len: int = 128,
        loss_mask_config: LossMaskConfig = LossMaskConfig(),
        max_examples: int | None = None,
        process_images: ProcessImages | None = None,
        columns: SFTColumnsConfig = SFTColumnsConfig(),
    ):
        self.logger = get_logger()
        self.name = name
        self.dataset = dataset
        self.size = len(self.dataset)
        self.renderers = renderers
        self.columns = columns
        # Default names are optional: a dataset carries either messages or
        # prompt/completion, and tools only for tool use. A name set in the
        # config must exist.
        for field in ("messages", "prompt", "completion", "tools", "message_loss_mask"):
            column = getattr(columns, field)
            if column != field and column not in dataset.column_names:
                raise ValueError(f"data.columns.{field} is {column!r}, but the dataset has only {dataset.column_names}")
        self.shuffle = shuffle
        self.seed = seed
        self.seq_len = seq_len
        self.loss_mask_config = loss_mask_config
        self.process_images = process_images
        if max_examples is not None:
            self.size = min(self.size, max_examples)
            self.dataset = self.dataset.take(max_examples)
        self.order: np.ndarray | range = range(self.size)
        self.order_pass: tuple[int, int, int] | None = None

    def _process(self, example: dict) -> dict | None:
        def resolve_messages(example: dict) -> list[dict]:
            # `messages` takes precedence over explicit split fields and is interpreted
            # as a whole-chat training sample with an empty prompt. Null-check rather
            # than key-check: Arrow schema union adds `messages: null` to
            # prompt/completion rows whenever other rows have a `messages` column.
            columns = self.columns
            if example.get(columns.messages) is not None:
                messages = normalize_messages(example[columns.messages], default_role="assistant")
            elif example.get(columns.prompt) is not None and example.get(columns.completion) is not None:
                messages = normalize_messages(example[columns.prompt], default_role="user") + normalize_messages(
                    example[columns.completion], default_role="assistant"
                )
            else:
                raise ValueError(
                    f"All examples in the dataset must have either a {columns.messages!r} column "
                    f"or both {columns.prompt!r} and {columns.completion!r} columns for SFT"
                )

            # Strip nulls before deserializing so genuine nulls inside tool-call
            # argument strings survive.
            messages = [_drop_null_fields(m) for m in messages]
            return deserialize_tool_calls(messages)

        messages = resolve_messages(example)

        # Tool schemas in OpenAI function-calling format, as a list of dicts or a
        # JSON-encoded string of one.
        tools = example.get(self.columns.tools) or []
        if isinstance(tools, str):
            tools = json.loads(tools)

        def should_mask(message: dict) -> bool:
            assert "role" in message, "Message must have a role"
            match message["role"]:
                case "user":
                    return self.loss_mask_config.user
                case "assistant":
                    return self.loss_mask_config.assistant
                case "system":
                    return self.loss_mask_config.system
                case "tool":
                    return self.loss_mask_config.tool
                case _:
                    raise ValueError(f"Invalid message role: {message['role']}")

        # Let the renderer identify sampled targets when assistant loss is enabled.
        role_to_mask = None if self.loss_mask_config.assistant else should_mask

        # Non-assistant roles are opted into the loss via the renderer's
        # body-only path: the message content is trained, not the role
        # scaffolding (e.g. <|im_start|>assistant) the harness emits.
        content_sft_roles = {role for role in ("user", "system", "tool") if getattr(self.loss_mask_config, role)}
        renderer = self.renderers(example)
        sample = build_training_sample(
            renderer,
            messages,
            role_to_mask=role_to_mask,
            tools=tools,
            content_sft_roles=content_sft_roles or None,
            ensure_final_stop=True,
            message_loss_mask=example.get(self.columns.message_loss_mask),
            process_multimodal=False,
        )
        input_ids = list(sample.token_ids)
        loss_mask = list(sample.loss_mask)
        images: list[dict[str, Tensor]] = []
        mm_token_type_ids: list[int] | None = None
        if sample.media:
            if self.process_images is None:
                raise ValueError("Set [model.vlm] on a model with image support to train on samples with images.")
            if any(media.kind != "image" for media in sample.media):
                raise ValueError("SFT supports images only, but the sample has other media")
            # One at a time, so that truncation can drop the last ones.
            processed = [self.process_images([load_image_part(media.part)]) for media in sample.media]
            images = [kwargs for kwargs, _ in processed]
            lengths = [length for _, (length,) in processed]
            *columns, image_ends = _expand_images(sample, lengths)
            input_ids, loss_mask, mm_token_type_ids = (column.tolist() for column in columns)

        # Causal shift: model predicts next token from current.
        target_ids = input_ids[1:]
        loss_mask = loss_mask[1:]
        input_ids = input_ids[:-1]
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids[:-1]

        if images and len(input_ids) > self.seq_len:
            # Never cut through an image: the model needs all of its tokens.
            cut = self.seq_len
            kept = int(np.searchsorted(image_ends, cut, side="right"))
            if kept < len(images):
                cut = min(cut, int(image_ends[kept]) - lengths[kept])
            self.logger.debug(
                f"Truncating example {example.get('__index', '')} from "
                f"{len(input_ids)} → {cut} tokens (budget={self.seq_len})"
            )
            images = images[:kept]
            input_ids = input_ids[:cut]
            target_ids = target_ids[:cut]
            loss_mask = loss_mask[:cut]
            mm_token_type_ids = mm_token_type_ids[:cut]
            if not set(renderer.get_stop_token_ids()) & set(target_ids):
                return None

        if sum(loss_mask[: self.seq_len]) == 0:
            self.logger.warning(
                f"Skipping example {example.get('__index', '')} because no trainable tokens were found within the context window ({self.seq_len}). This is to prevent NaN loss."
            )
            return None

        assert len(input_ids) == len(loss_mask) == len(target_ids), (
            f"input_ids, loss_mask and target_ids must have the same length, but got {len(input_ids)=}, {len(loss_mask)=}, {len(target_ids)=}"
        )
        assert sum(loss_mask) > 0, "There are no tokens in this sample that contribute to the loss"
        assert set(renderer.get_stop_token_ids()) & set(target_ids), (
            "A renderer stop token must be present in target_ids"
        )

        mm_kwargs = {key: torch.cat([image[key] for image in images]) for key in images[0]} if images else None

        return {
            "input_ids": np.array(input_ids, dtype=np.int64),
            "target_ids": np.array(target_ids, dtype=np.int64),
            "loss_mask": np.array(loss_mask, dtype=bool),
            "position_ids": np.arange(len(input_ids)),
            "seq_lens": [len(input_ids)],
            "mm_kwargs": mm_kwargs,
            "mm_token_type_ids": np.array(mm_token_type_ids, dtype=np.int64) if mm_token_type_ids is not None else None,
        }

    def sample(self, k: int, *, stride: int | None = None) -> Sample | None:
        """The ``k``-th sample, or None if the row has no trainable tokens within ``seq_len``."""
        pass_, index = divmod(k, self.size)
        step = stride or 1
        position, offset = divmod(index, step)
        key = pass_, offset, step
        if key != self.order_pass:
            # Use the same seeded permutation as Dataset.shuffle. Keep only the
            # rows this worker draws, without materializing a Python list of all indices.
            if self.shuffle:
                dtype = np.uint32 if self.size <= 2**32 else np.uint64
                self.order = np.random.default_rng(self.seed + pass_).permutation(self.size)[offset::step].astype(dtype)
            else:
                self.order = range(offset, self.size, step)
            self.order_pass = key
        row = int(self.order[position])
        example = cast(dict, self.dataset[row])
        example.setdefault("__index", row)
        sample = self._process(example)
        if sample is not None:
            self.logger.debug(
                f"Yield example {example.get('__index', '')} from {self.name} with {len(sample['input_ids'])} tokens "
                f"({sample['loss_mask'].sum()} trainable tokens)"
            )
        return sample


class SFTDataset(StatefulIterableDataset):
    """Samples drawn from one or more sources by weight.

    The sources take turns by due time (weighted fair queuing, `due`): the next draw goes to the source with the
    smallest ``(draws + 1 - start) / weight``, ties to the first, so every stretch of draws holds the mixture; ``start``
    is every source's draws when the mixture last changed. Without weights, a source's weight is its number of rows,
    and every ``sum(rows)`` draws read each source exactly once (an epoch). Every data rank walks the same draws and
    keeps every ``data_world_size``-th one, so the draws are the same on every rank, for any number of ranks, and
    after a resume."""

    def __init__(
        self,
        sources: list["HFSource | FakeSource | MVCCJsonlSource"],
        weights: list[float] | None = None,
        max_epochs: int | None = None,
        dp_rank: int = 0,
        dp_size: int = 1,
    ):
        super().__init__(dp_rank, dp_size)
        self.sources = sources
        if weights is None:
            weights = [1.0] if len(sources) == 1 else [float(source.size) for source in sources]
        assert len(weights) == len(sources) and sum(weights) > 0
        self.weights = weights
        self.num_rows = sum(source.size for source in sources if source.size is not None)
        assert max_epochs is None or self.num_rows > 0, "max_epochs needs a source with rows"
        self.max_epochs = max_epochs
        self.mixture = {
            source.name: {"weight": weight, "rows": source.size} for source, weight in zip(sources, weights)
        }
        self.draws, self.start = [0] * len(sources), [0] * len(sources)

    def state_dict(self) -> dict:
        names = [source.name for source in self.sources]
        self._setup_world_info()
        return {
            "step": self.step,
            "epoch": self.epoch,
            "draws": dict(zip(names, self.draws)),
            "start": dict(zip(names, self.start)),
            "sources": self.mixture,
            "layout": [self.data_rank, self.data_world_size],
        }

    def load_state_dict(self, state_dict: dict):
        super().load_state_dict(state_dict)
        # TODO(0.14.0): require "draws", "sources" and "start", with test_resume_single_source_from_state_without_draws
        # and the docs sentence on such checkpoints. It reads states saved before named sources.
        if "draws" not in state_dict:
            # A single-source state from before sources had names: every step was a draw of that source, and its
            # counters were keyed by split.
            (source,) = self.sources
            state_dict = {**state_dict, "draws": {source.name: self.step}}
            for counts in (self.num_samples, self.num_tokens):
                total = sum(counts.values())
                counts.clear()
                counts[source.name] = total
        # Sources match by name (`mixture_changed`). A state from before they were recorded has the configured ones.
        saved = state_dict.get("sources", self.mixture)
        draws, start = state_dict["draws"], state_dict.get("start", {})
        if draws.keys() != saved.keys():
            raise ValueError(
                f"The checkpoint's SFT data state has the sources {list(draws)}, not the configured {list(saved)}: "
                "resume once with the sources it was saved with"
            )
        self._setup_world_info()
        # A changed mixture, or one the state does not record, counts the due times from here.
        if mixture_changed(saved, self.mixture, log=self.data_rank == 0) or "sources" not in state_dict:
            start = draws
        names = [source.name for source in self.sources]
        self.draws = [draws.get(name, 0) for name in names]
        self.start = [start.get(name, 0) for name in names]
        for counts in (self.num_samples, self.num_tokens):
            for name in counts.keys() - set(names):
                del counts[name]

    def saved_view(
        self,
        dataloader: StatefulDataLoader,
        directory: Path | None,
        rank: int,
        world_size: int,
        *,
        read_rank_state: Callable[[int], dict | None] | None = None,
    ) -> list:
        """What rank ``rank`` of ``world_size`` adds to the decision of a resume (`start_together`), from the saved
        files ``directory / rank_<rank>.pt``, ``rank_<rank + world_size>.pt``, ... (the ranks read every file between
        them, also on fewer ranks than the saved run):

        - the draw every saved worker had reached and whether it held a sample drawn but not packed, by its data rank
          and number of data ranks;
        - the dataset state of the saved worker that got furthest;
        - whether something changed for this rank: the mixture, or its workers loaded states that other data ranks
          saved (another number of GPUs, model-parallel layout or workers, or a state from before the layout was
          recorded).

        The view is plain JSON data, so the ranks can gather it."""
        positions, furthest = [], None
        for saved_rank in itertools.count(rank, world_size):
            if read_rank_state is not None:
                loaded_state = read_rank_state(saved_rank)
                if loaded_state is None:
                    break
            else:
                if directory is None:
                    break
                path = directory / f"rank_{saved_rank}.pt"
                if not path.exists():
                    break
                loaded_state = load_dataloader_state(path)
            worker_snapshots = (
                loaded_state["_snapshot"]["_worker_snapshots"]
                if "_snapshot" in loaded_state
                else {"worker_0": {"dataset_state": loaded_state.get("dataset_state", {})}}
            )
            for key, worker in worker_snapshots.items():
                state = worker["dataset_state"]
                # TODO(0.14.0): require "layout", with the old_state cases of test_dataloader.py and the
                # `data_world is None` branch of `start_together`. States saved before it have none.
                layout = state["dataset"].get("layout", [[saved_rank, key], None])
                positions.append([layout, state["dataset"]["step"], "pending_sample" in state])
                if furthest is None or state["dataset"]["step"] > furthest["step"]:
                    furthest = state["dataset"]
        loaded = list(get_dataset_state(dataloader).values())
        workers = max(dataloader.num_workers, 1)
        layouts = [[self.dp_rank * workers + worker, self.dp_size * workers] for worker in range(workers)]
        moved = [state.get("layout") for state in loaded] != layouts
        changed = moved or mixture_changed(loaded[0].get("sources", self.mixture), self.mixture, log=False)
        return [positions, furthest, changed]

    def start_together(self, dataloader: StatefulDataLoader, views: list[list]) -> tuple[int, int] | None:
        """Decide a resume the same way on every rank, from what every rank saw (`saved_view`). If anything changed,
        every worker reads on from the dataset state of the saved worker that got furthest: at a draw, the state is
        the same on every data rank. The others' draws up to there and the samples drawn but not packed are not
        trained on. Returns that draw and the number of those draws (for states from before the layout was recorded,
        as if every worker's last draw was its own), else None."""
        if not any(changed for *_, changed in views):
            return None
        # The model-parallel ranks of a data rank save the same workers: count every layout once.
        positions = {
            json.dumps(layout): (layout, step, pending) for saved, *_ in views for layout, step, pending in saved
        }
        furthest = max((state for _, state, _ in views if state is not None), key=lambda state: state["step"])
        dataloader.load_state_dict(with_workers(dataloader.next_iter_state, dataloader.num_workers, furthest))
        skipped = 0
        for (data_rank, data_world), step, pending in positions.values():
            if data_world is None:
                data_rank, data_world = (step - 1) % len(positions), len(positions)
            # The draws of data rank d of W before draw n: those with k % W == d.
            skipped += (furthest["step"] - data_rank - 1) // data_world - (step - data_rank - 1) // data_world + pending
        return furthest["step"], skipped

    def next_source(self) -> int:
        return int(np.argmin(due(np.array(self.draws) + 1, np.array(self.start), np.array(self.weights))))

    def progress(self, state: dict) -> dict[str, float]:
        """Every source's draws and, for a source with rows, its passes over them (``epoch``) in ``state``."""
        metrics = {}
        for source in self.sources:
            draws = state["draws"].get(source.name, 0)
            metrics[f"progress/{source.name}/num_samples"] = draws
            if source.size:
                metrics[f"progress/{source.name}/epoch"] = draws / source.size
        return metrics

    def __iter__(self):
        self._setup_world_info()
        single = len(self.sources) == 1
        limit = None if self.max_epochs is None else self.max_epochs * self.num_rows
        while limit is None or self.step < limit:
            if single:
                # Skip straight to this worker's next draw. Checkpoints include
                # all earlier draws, including those owned by other workers.
                take = (self.data_rank - self.step) % self.data_world_size + 1
                if limit is not None:
                    take = min(take, limit - self.step)
                self.draws[0] += take
                self.step += take
                index = 0
            else:
                index = self.next_source()
                self.draws[index] += 1
                self.step += 1
            if self.num_rows:
                rows_drawn = (
                    self.draws[0]
                    if single
                    else sum(draws for item, draws in zip(self.sources, self.draws) if item.size is not None)
                )
                self.epoch = max(rows_drawn - 1, 0) // self.num_rows
            if (self.step - 1) % self.data_world_size != self.data_rank:
                continue
            source = self.sources[index]
            k = self.draws[index] - 1
            if single and isinstance(source, HFSource):
                sample = source.sample(k, stride=self.data_world_size)
            else:
                sample = source.sample(k)
            if sample is None:
                continue
            self.num_samples[source.name] += 1
            self.num_tokens[source.name] += len(sample["input_ids"])
            yield sample


class MVCCJsonlSource:
    """Pre-tokenized MVCC MutationProgram JSONL source for assistant-only KV-mutation SFT.

    Supports both single-agent (``segments``) and multi-agent shared-DAG (``agents``) programs.
    Each row's token stream matches ``segment_computed_length`` exactly so ``compile_inkling2_mvcc_plan``
    replays every live KV mutation (``evict_blocks``, ``evict_and_compact_tokens``, ``scale_kv``,
    ``affine_kv``, ``copy_span_kv``, ``import_span_kv``, ``fork``) in a single differentiable
    FlexAttention pass while supervising only assistant-generated tokens.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        name: str,
        program_field: str = "kv_mutation_program",
        shuffle: bool = True,
        seed: int = 0,
        seq_len: int = 65536,
        max_examples: int | None = None,
    ):
        self.logger = get_logger()
        self.name = name
        self.path = Path(path)
        self.program_field = program_field
        self.shuffle = shuffle
        self.seed = seed
        self.seq_len = seq_len

        raw_rows: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                prog_raw = rec.get(program_field) or rec.get("mutation_program")
                if prog_raw is None:
                    continue
                raw_rows.append(
                    {
                        "rollout_id": str(rec.get("rollout_id") or rec.get("id") or len(raw_rows)),
                        "program_json": prog_raw if isinstance(prog_raw, str) else json.dumps(prog_raw),
                        "kv_unit_block_size": rec.get("kv_unit_block_size"),
                    }
                )
        if max_examples is not None:
            raw_rows = raw_rows[:max_examples]
        if not raw_rows:
            raise ValueError(f"MVCCJsonlSource {name!r} found 0 valid rows in {self.path}")
        self.rows = raw_rows
        self.size = len(raw_rows)
        self._order_pass: int | None = None
        self._order: list[int] = list(range(self.size))

    def _index_for(self, k: int) -> int:
        pass_idx, pos = divmod(k, self.size)
        if self.shuffle and pass_idx != self._order_pass:
            rng = np.random.default_rng([self.seed, pass_idx])
            self._order = rng.permutation(self.size).tolist()
            self._order_pass = pass_idx
        return self._order[pos]

    def sample(self, k: int) -> Sample | None:
        from prime_rl.inference.vllm.kv_mutations.mutation_program import (
            MutationProgram,
            program_agents,
            program_computed_length,
        )

        row = self.rows[self._index_for(k)]
        prog = MutationProgram.from_json(row["program_json"])

        # Normalize duplicate trailing turn_idx (e.g. [0..13, 0] -> [0..14]) and resolve
        # split-segment agent IDs (`<aid>__seg0`) in cross-agent import_span_kv references.
        agents = program_agents(prog)
        for ag in agents:
            seen_t: set[int] = set()
            for s_i, seg in enumerate(ag.segments):
                if int(seg.turn_idx) in seen_t:
                    seg.turn_idx = s_i
                seen_t.add(int(seg.turn_idx))
        if prog.is_multi_agent():
            segs_by_key = {(ag.agent_id, int(seg.turn_idx)): seg for ag in prog.agents for seg in ag.segments}
            for ag in prog.agents:
                for seg in ag.segments:
                    for op in seg.edits_after_turn:
                        if op.op == "import_span_kv" and op.src_agent_id and op.src_turn_idx is not None:
                            key = (op.src_agent_id, int(op.src_turn_idx))
                            if key not in segs_by_key:
                                prefix = f"{op.src_agent_id}__seg"
                                matches = [
                                    (cand_aid, cand_seg)
                                    for (cand_aid, cand_t), cand_seg in segs_by_key.items()
                                    if cand_aid.startswith(prefix) and cand_t == int(op.src_turn_idx)
                                ]
                                if matches:
                                    op.src_agent_id = matches[0][0]

        in_parts: list[int] = []
        tgt_parts: list[int] = []
        mask_parts: list[bool] = []

        for ag in agents:
            for seg in ag.segments:
                in_ids = [int(t) for t in seg.input_token_ids]
                gen_ids = [int(t) for t in seg.generated_token_ids]
                n_in = len(in_ids)
                n_gen = len(gen_ids)
                if n_in == 0 and n_gen == 0:
                    continue
                if seg.dropped_trailing_token and n_gen > 0:
                    seg_in = in_ids + gen_ids[:-1]
                    if n_in > 0:
                        seg_tgt = [0] * (n_in - 1) + gen_ids
                        seg_mask = [False] * (n_in - 1) + [True] * n_gen
                    else:
                        seg_tgt = gen_ids[1:]
                        seg_mask = [True] * (n_gen - 1)
                else:
                    seg_in = in_ids + gen_ids
                    if n_in > 0 and n_gen > 0:
                        seg_tgt = [0] * (n_in - 1) + gen_ids + [0]
                        seg_mask = [False] * (n_in - 1) + [True] * n_gen + [False]
                    elif n_gen > 1:
                        seg_tgt = gen_ids[1:] + [0]
                        seg_mask = [True] * (n_gen - 1) + [False]
                    else:
                        seg_tgt = [0] * len(seg_in)
                        seg_mask = [False] * len(seg_in)
                assert len(seg_in) == len(seg_tgt) == len(seg_mask)
                in_parts.extend(seg_in)
                tgt_parts.extend(seg_tgt)
                mask_parts.extend(seg_mask)

        if not in_parts:
            return None

        if len(in_parts) > self.seq_len:
            prog = prog.truncate(self.seq_len)
            cut = program_computed_length(prog)
            in_parts = in_parts[:cut]
            tgt_parts = tgt_parts[:cut]
            mask_parts = mask_parts[:cut]

        if not in_parts or not any(mask_parts):
            self.logger.warning(
                f"Skipping MVCC example {row['rollout_id']}: no trainable tokens within seq_len={self.seq_len}"
            )
            return None

        total_comp = program_computed_length(prog)
        assert len(in_parts) == total_comp, (
            f"MVCC token mismatch on {row['rollout_id']}: len(input_ids)={len(in_parts)} != program={total_comp}"
        )
        unit_bs = int((prog.metadata or {}).get("unit_block_size") or row.get("kv_unit_block_size") or 64)
        n_tok = len(in_parts)
        return {
            "input_ids": np.asarray(in_parts, dtype=np.int64),
            "target_ids": np.asarray(tgt_parts, dtype=np.int64),
            "position_ids": np.arange(n_tok, dtype=np.int64),
            "loss_mask": np.asarray(mask_parts, dtype=bool),
            "seq_lens": [n_tok],
            "mm_kwargs": None,
            "mm_token_type_ids": None,
            "mutation_programs": [prog.to_json()],
            "kv_unit_block_size": unit_bs,
        }


def load_sft_dataset(config: SFTDataConfig) -> dict[str, Dataset]:
    """Load the rows of every HF source, by source name. This is the expensive I/O step."""
    datasets = {}
    for source in config.source:
        if source.format == "mvcc_jsonl":
            continue
        get_logger().debug(f"Loading source {source.name}: {source.dataset} {source.subset=} {source.split=}")
        dataset = cast(
            Dataset, load_dataset(source.dataset, source.subset, split=source.split, revision=source.revision)
        )
        datasets[source.name] = dataset
    return datasets


def setup_sft_dataset(
    tokenizer: PreTrainedTokenizer,
    config: SFTDataConfig,
    *,
    dp_rank: int,
    dp_size: int,
    max_epochs: int | None = None,
    raw_datasets: dict[str, Dataset] | None = None,
    renderer_config: RendererConfig | None = None,
    process_images: ProcessImages | None = None,
) -> SFTDataset:
    if config.fake is not None:
        fake = FakeSource(
            tokenizer.vocab_size,
            config.seq_len,
            length=config.fake.length,
            input_ids=config.fake.input_ids,
            seed=config.seed,
        )
        return SFTDataset([fake], dp_rank=dp_rank, dp_size=dp_size)
    has_hf = any(source.format != "mvcc_jsonl" for source in config.source)
    if has_hf and renderer_config is None:
        raise ValueError("SFT data requires a renderer config.")
    if has_hf and raw_datasets is None:
        raw_datasets = load_sft_dataset(config)
    sources = []
    for source in config.source:
        if source.format == "mvcc_jsonl":
            sources.append(
                MVCCJsonlSource(
                    source.dataset,
                    name=source.name,
                    program_field=source.mvcc_program_field,
                    shuffle=config.shuffle,
                    seed=config.seed,
                    seq_len=config.seq_len,
                )
            )
            continue
        assert renderer_config is not None and raw_datasets is not None
        source_renderer_config = renderer_config
        if source.renderer:
            if isinstance(renderer_config, AutoRendererConfig):
                raise ValueError(
                    f"data.source {source.name!r} sets renderer arguments, which require a typed renderer config "
                    "(e.g. [renderer] name = 'qwen3.8'), not renderer.name = 'auto'"
                )
            source_renderer_config = merge_chat_template_kwargs(renderer_config, source.renderer)
        renderers = RendererResolver(tokenizer, source_renderer_config, columns=source.columns.renderer)
        sources.append(
            HFSource(
                raw_datasets[source.name],
                renderers,
                name=source.name,
                shuffle=config.shuffle,
                seed=config.seed,
                seq_len=config.seq_len,
                loss_mask_config=config.loss_mask,
                process_images=process_images,
                columns=source.columns,
            )
        )
    weights = [source.weight for source in config.source]
    return SFTDataset(
        sources,
        weights=None if None in weights else weights,
        max_epochs=max_epochs,
        dp_rank=dp_rank,
        dp_size=dp_size,
    )
