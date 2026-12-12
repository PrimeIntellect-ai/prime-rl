"""Pretraining data: units of the documents in datatrove tokenized shards, sampled from one or more sources into rows of
``seq_len`` tokens."""

import hashlib
import json
import os
import resource
import socket
import tempfile
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.configs.components.trainer.data import PretrainDataConfig
from prime_rl.trainer.data import SKIP_DATALOADER, StatefulIterableDataset, due, mixture_changed
from prime_rl.utils.bin_packing import fill_rows
from prime_rl.utils.distributed import all_gather_bytes
from prime_rl.utils.logger import get_logger

# Every step looks up documents in files of every source, so files stay open: up to the soft limit on open files (one
# descriptor each, some left for the rest), and at most MAX_OPEN_FILES (one memory map each; Linux allows 65530 per
# process by default). The least recently used are closed.
MAX_OPEN_FILES = 32768
# The dtype of the document indexes' end offsets.
INDEX = np.dtype("<u8")
# The memory maps of a process's token and index files, by path, shared by all its TokenShards and opened on first use.
OPEN_FILES: OrderedDict[str, np.ndarray] = OrderedDict()


def memmap(path: str, dtype: np.dtype) -> np.ndarray:
    if path in OPEN_FILES:
        OPEN_FILES.move_to_end(path)
    else:
        # A plain array over the map: indexing it costs a fraction of indexing an np.memmap.
        OPEN_FILES[path] = np.memmap(path, dtype=dtype, mode="r").view(np.ndarray)
        soft_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        if len(OPEN_FILES) > min(MAX_OPEN_FILES, max(64, soft_limit - 1024)):
            OPEN_FILES.popitem(last=False)
    return OPEN_FILES[path]


# The cursor's lists of a count per source.
SOURCE_COUNTS = ("units", "tokens", "mix_start", "pieces", "piece_tokens")
# Keys the order that subsets take units in apart from the order of the passes: any constant other than 0 does.
SUBSET_KEY = 0xD1B54A32D192ED03


def save(path: Path, array: np.ndarray) -> None:
    """Written whole, then renamed: ranks that write the same file at once never read a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".npy")
    with os.fdopen(descriptor, "wb") as file:
        np.save(file, array)
    os.replace(temporary, path)


def raise_open_files_limit() -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and soft < hard:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))


def mix(values: np.ndarray) -> np.ndarray:
    """SplitMix64's output function, increment included (Steele, Lea and Flood, "Fast splittable pseudorandom number
    generators", 2014; constants from Vigna's reference implementation): a bijective hash of uint64 values."""
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values ^= values >> np.uint64(30)
    values *= np.uint64(0xBF58476D1CE4E5B9)
    values ^= values >> np.uint64(27)
    values *= np.uint64(0x94D049BB133111EB)
    values ^= values >> np.uint64(31)
    return values


def permute(indices: np.ndarray, n: np.ndarray | int, key: np.ndarray | int) -> np.ndarray:
    """A pseudo-random permutation of ``range(n)``, chosen by ``key``, at ``indices`` (``n`` and ``key`` may differ per
    index): a 4-round Feistel network on the smallest even number of bits that holds ``n``, applied again to values of
    ``n`` or more until they fall below (cycle walking; Black and Rogaway, "Ciphers with arbitrary finite domains", 2002).

    A stored permutation (``rng.permutation(n)``) costs 8 bytes per unit in every dataloader worker: fine at 10B tokens,
    tens of GB at 10T. This one builds no table, and a unit's position is a pure function of (key, index)."""
    values = np.asarray(indices, dtype=np.uint64).copy()
    # Most batches use a single permutation. Keep the domain and the
    # four round keys scalar instead of duplicating them on every walk.
    scalar_n = np.ndim(n) == 0
    scalar_key = np.ndim(key) == 0
    n = np.asarray(n, dtype=np.uint64)
    if not scalar_n:
        n = np.broadcast_to(n, values.shape)
    # frexp's exponent of a positive integer below 2**53 is its bit length.
    half = np.maximum(1, (np.frexp((n - np.uint64(1)).astype(np.float64))[1] + 1) // 2).astype(np.uint64)
    mask = (np.uint64(1) << half) - np.uint64(1)
    round_keys = mix(np.asarray(key, dtype=np.uint64)[..., None] + np.arange(4, dtype=np.uint64))
    if not scalar_key:
        round_keys = np.broadcast_to(round_keys, (*values.shape, 4))
    walking, current = np.arange(len(values)), values
    while len(walking):
        left, right = current >> half, current & mask
        for round_key in round_keys.T:
            left, right = right, left ^ (mix(right ^ round_key) & mask)
        current = (left << half) | right
        done = current < n
        values[walking[done]] = current[done]
        if done.all():
            break
        pending = ~done
        walking, current = walking[pending], current[pending]
        if not scalar_n:
            n, half, mask = n[pending], half[pending], mask[pending]
        if not scalar_key:
            round_keys = round_keys[pending]
    return values.astype(np.int64)


def token_dtype(file: Path) -> np.dtype:
    first_line = Path(f"{file}.metadata").read_text().splitlines()[0]
    return np.dtype(f"<u{int(first_line.rsplit('|', 1)[1])}")


class TokenShards:
    """Datatrove tokenized shards in one or more folders, all their non-empty files in folder order, then file name
    order.

    ``<name>.ds`` holds the token ids (little-endian, 2 or 4 bytes as recorded on the first line of
    ``<name>.ds.metadata``) and ``<name>.ds.index`` the uint64 end offset of every document. File boundaries are
    document boundaries. The documents are numbered in file order (``doc_offsets``: the number of the first document of
    every file)."""

    def __init__(self, paths: list[Path]):
        self.paths, self.files = paths, []
        for path in paths:
            files = sorted(path.glob("*.ds"))
            if not files:
                raise FileNotFoundError(f"No datatrove .ds files in {path}")
            # Without empty files, which hold no tokens (and np.memmap can't map).
            self.files += [file for file in files if file.stat().st_size]
        self.dtypes = [token_dtype(file) for file in self.files]
        sizes = [file.stat().st_size // dtype.itemsize for file, dtype in zip(self.files, self.dtypes)]
        self.index_stats = [os.stat(f"{file}.index") for file in self.files]
        self.starts = np.cumsum([0, *sizes])
        self.num_tokens = int(self.starts[-1])
        self.doc_offsets = np.cumsum([0, *(stat.st_size // 8 for stat in self.index_stats)])
        self.num_documents = int(self.doc_offsets[-1])

    @classmethod
    def join(cls, parts: list["TokenShards"]) -> "TokenShards":
        """The files of ``parts`` as one TokenShards, without reading the folders again."""
        joined = cls.__new__(cls)
        for name in ("paths", "files", "dtypes", "index_stats"):
            setattr(joined, name, [item for part in parts for item in getattr(part, name)])
        joined.starts = np.cumsum([0, *(n for part in parts for n in np.diff(part.starts))])
        joined.num_tokens = int(joined.starts[-1])
        joined.doc_offsets = np.cumsum([0, *(n for part in parts for n in np.diff(part.doc_offsets))])
        joined.num_documents = int(joined.doc_offsets[-1])
        return joined

    def tokens(self, file_index: int) -> np.ndarray:
        return memmap(str(self.files[file_index]), self.dtypes[file_index])

    def index(self, file_index: int) -> np.ndarray:
        """The file's document ends."""
        return memmap(f"{self.files[file_index]}.index", INDEX)

    def long_documents(self, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        """The documents longer than ``seq_len`` (their numbers) and their pieces of ``seq_len`` tokens beyond the
        first, read from every file's document index."""
        found = []
        for file_index, file in enumerate(self.files):
            # Read once, so not kept open.
            doc_ends = np.memmap(f"{file}.index", dtype="<u8", mode="r")
            # Bound temporary memory independently of shard size. Subtract
            # adjacent offsets directly, including the previous chunk's end.
            for begin in range(0, len(doc_ends), 1 << 20):
                ends = doc_ends[begin : begin + (1 << 20)].view(np.ndarray)
                lengths = np.empty(len(ends), dtype=np.int64)
                lengths[0] = int(ends[0]) - (int(doc_ends[begin - 1]) if begin else 0)
                np.subtract(ends[1:], ends[:-1], out=lengths[1:], casting="unsafe")
                long = np.flatnonzero(lengths > seq_len)
                if len(long):
                    found.append(
                        np.stack([self.doc_offsets[file_index] + begin + long, (lengths[long] - 1) // seq_len])
                    )
        documents, pieces = np.concatenate([np.empty((2, 0), dtype=np.int64), *found], axis=1)
        return documents, pieces


class Step(NamedTuple):
    """A step's units in the order they were drawn, the cut one cut (``units``: a unit's source, file, begin, end,
    doc_begin and doc_end, the tokens ``[begin, end)`` of the file in its document ``[doc_begin, doc_end)``), and its
    rows: every row's pieces (``pieces`` ``[row_starts[r], row_starts[r + 1])``), each a unit, an offset in it and a
    length."""

    units: np.ndarray
    pieces: np.ndarray
    row_starts: np.ndarray

    def row_segments(self, row: int) -> np.ndarray:
        """The row's pieces as units, one per line."""
        unit, offset, length = self.pieces[self.row_starts[row] : self.row_starts[row + 1]].T
        segments = self.units[unit]
        segments[:, 2] += offset
        segments[:, 3] = segments[:, 2] + length
        return segments


class TokenSampler:
    """Plans every step's ``batch_size`` rows of ``seq_len`` tokens from a cursor of a few counters (`start`, `plan`).

    A unit is a document or a ``seq_len`` piece of a longer one. A source reads its units (or, with ``repetitions``, a
    fixed seeded subset) in passes, each in a keyed order (`permute`). Units are taken in order of due time, their
    source's tokens since the mixture last changed over its weight (weighted fair queuing); the unit that crosses the
    step's end is cut, and `fill_rows` packs the step into full rows, each in a seeded order. A resumed run can change
    the mixture (`resume`). ``cache_dir`` keeps the long-document table and the subsets."""

    def __init__(
        self,
        names: list[str],
        sources: list[TokenShards],
        weights: list[float],
        repetitions: list[float | None],
        batch_size: int,
        seq_len: int,
        seed: int = 0,
        max_steps: int | None = None,
        cache_dir: Path | None = None,
        resume: tuple[dict, int] | None = None,
    ):
        self.names, self.sources, self.repetitions = names, sources, repetitions
        self.batch_size, self.seq_len, self.seed = batch_size, seq_len, seed
        self.max_steps, self.cache_dir = max_steps, cache_dir
        # The files of all sources, numbered in source order, and every source's first.
        self.shards = TokenShards.join(sources)
        self.first_files = np.cumsum([0, *(len(shards.files) for shards in sources)])[:-1]
        self.num_documents = np.array([shards.num_documents for shards in sources], dtype=np.int64)
        self.num_tokens = np.array([shards.num_tokens for shards in sources], dtype=np.int64)
        # The number of every source's first document, and of every file's, in the documents of all sources.
        self.source_documents = np.cumsum([0, *self.num_documents])
        self.file_documents = self.shards.doc_offsets[:-1]
        self.long_documents, self.pieces_before = self.long_document_table(cache_dir)
        # The further pieces of all sources before every source's first.
        self.source_pieces = self.pieces_before[np.searchsorted(self.long_documents, self.source_documents)]
        self.num_units = self.num_documents + np.diff(self.source_pieces)
        self.keys = mix(np.uint64(seed) + np.array([zlib.crc32(name.encode()) for name in names], dtype=np.uint64))
        self.subset_keys = mix(self.keys ^ np.uint64(SUBSET_KEY))
        self.offered = (None, None)
        self.weights = np.array(weights) / sum(weights)
        # Every source's tokens over the run.
        self.run_tokens = None if max_steps is None else max_steps * batch_size * seq_len * self.weights
        # The units and tokens of every source's (sub)set.
        self.subsets = np.array([times is not None for times in repetitions])
        self.set_units, self.set_tokens = self.num_units.copy(), self.num_tokens.copy()
        # A state of another format fails to load with its own error (`TokenDataset.load_state_dict`).
        if resume is not None and "mix_start" in resume[0].get("cursor", {}):
            self.resize_subsets(*resume)
        else:
            for source in np.flatnonzero(self.subsets & (self.weights > 0)):
                self.subset(source, self.run_tokens[source] / repetitions[source])

    def subset_settings(self, source: int) -> list:
        """What the source's subset depends on: its size, and the order its units are taken in (``seed``)."""
        weight, repetitions = float(self.weights[source]), self.repetitions[source]
        return [weight, repetitions, self.max_steps, self.batch_size, self.seq_len, self.seed]

    def resize_subsets(self, state: dict, steps: int) -> None:
        """Size the subsets of a run resumed after ``steps`` steps from a checkpoint's data state ``state``. A source
        whose subset settings (`subset_settings`) are the checkpoint's, or that is paused (weight 0), keeps its subset.
        Otherwise its subset holds the tokens it reads over the whole run, the ones already read and its share of the
        remaining steps at these settings, over its repetitions."""
        plan, read = state["plan"], dict(zip(state["plan"]["sources"], state["cursor"]["tokens"]))
        if any(isinstance(saved, int) for saved in plan["subsets"].values()):
            raise ValueError(
                "The checkpoint's data state records its subsets without what they depend on, so the run can't resume "
                f"it. {SKIP_DATALOADER}"
            )
        for source in np.flatnonzero(self.subsets):
            name, saved = self.names[source], plan["subsets"].get(self.names[source])
            if saved is not None and (saved["settings"] == self.subset_settings(source) or self.weights[source] == 0):
                self.set_units[source], self.set_tokens[source] = saved["units"], saved["tokens"]
            elif self.weights[source] > 0:
                steps_left = max(self.max_steps - steps, 0)
                remaining = steps_left * self.batch_size * self.seq_len * self.weights[source]
                self.subset(source, (read.get(name, 0) + remaining) / self.repetitions[source])

    def long_document_table(self, cache_dir: Path | None) -> tuple[np.ndarray, np.ndarray]:
        """The long documents of all sources (`TokenShards.long_documents`), by their numbers in the documents of all
        sources, and the further pieces of all sources before each one's (and in all, at the end). With ``cache_dir``,
        the table is kept there under a hash of ``seq_len`` and every index file's path, size and modification time:
        a later start (or rank) maps it instead of reading the indexes again, and changed folders get a new one."""
        if cache_dir is not None:
            cache = cache_dir / f"long-documents-{self.cache_key(range(len(self.sources)))}.npy"
            if cache.exists():
                table = np.load(cache, mmap_mode="r")
                return table[0, :-1], table[1]
        tables = [shards.long_documents(self.seq_len) for shards in self.sources]
        documents = np.concatenate([start + docs for start, (docs, _) in zip(self.source_documents, tables)])
        pieces_before = np.cumsum([0, *np.concatenate([pieces for _, pieces in tables])])
        if cache_dir is not None:
            save(cache, np.stack([np.r_[documents, 0], pieces_before]))
        return documents, pieces_before

    def cache_key(self, sources, *extra) -> str:
        """A hash of ``seq_len``, every index file's path, size and modification time of ``sources``, and ``extra``."""
        stats = [
            (str(file.absolute()), stat.st_size, stat.st_mtime_ns)
            for source in sources
            for file, stat in zip(self.sources[source].files, self.sources[source].index_stats)
        ]
        return hashlib.sha256(repr([self.seq_len, stats, *extra]).encode()).hexdigest()[:24]

    def subset(self, source: int, tokens: float) -> None:
        """Set the units and tokens of the source's subset of ``tokens`` tokens: the first units of an order drawn from
        ``seed`` and the source's name, until they hold ``tokens`` (one unit more at most)."""
        name = self.names[source]
        if tokens > self.num_tokens[source]:
            raise ValueError(
                f"Source {name}: its share x the run's tokens / repetitions needs {tokens:,.0f} unique tokens but has "
                f"{self.num_tokens[source]:,}; raise repetitions, lower the weight, or train fewer steps"
            )
        if tokens < self.seq_len:
            raise ValueError(
                f"Source {name}: its subset would hold {tokens:,.1f} tokens, fewer than seq_len ({self.seq_len}); "
                "lower repetitions, raise the weight, or train more steps"
            )
        if self.cache_dir is not None:
            cache = self.cache_dir / f"subset-{self.cache_key([source], self.seed, name, round(tokens))}.npy"
            if cache.exists():
                self.set_units[source], self.set_tokens[source] = np.load(cache).tolist()
                return
        units = set_tokens = 0
        while set_tokens < tokens:
            # In chunks of 2^20 units of the order.
            order = np.arange(units, min(units + (1 << 20), self.num_units[source]))
            chunk = permute(order, self.num_units[source], self.subset_keys[source])
            cumulative = set_tokens + np.cumsum(self.unit_lengths(np.full_like(chunk, source), chunk))
            taken = min(int(np.searchsorted(cumulative, tokens)) + 1, len(order))
            units, set_tokens = units + taken, int(cumulative[taken - 1])
        if self.cache_dir is not None:
            save(cache, np.array([units, set_tokens]))
        self.set_units[source], self.set_tokens[source] = units, set_tokens

    def unit_lengths(self, sources: np.ndarray, units: np.ndarray) -> np.ndarray:
        """The tokens of units ``units`` of sources ``sources``, read from the document indexes file by file."""
        files, local, pieces = self.documents(sources, units)
        lengths = np.empty(len(units), dtype=np.int64)
        order = np.argsort(files, kind="stable")
        bounds = np.flatnonzero(np.diff(files[order])) + 1
        for chosen in np.split(order, bounds):
            doc_ends = self.shards.index(files[chosen[0]])
            ends = doc_ends[local[chosen]].astype(np.int64)
            begins = np.where(local[chosen] > 0, doc_ends[np.maximum(local[chosen] - 1, 0)].astype(np.int64), 0)
            lengths[chosen] = np.minimum(ends - begins - pieces[chosen] * self.seq_len, self.seq_len)
        return lengths

    def start(self) -> dict:
        return {key: [0] * len(self.sources) for key in SOURCE_COUNTS} | {"rows": 0, "rest": None}

    def documents(self, sources: np.ndarray, units: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The file, document in the file and piece of units ``units`` of sources ``sources``."""
        documents = self.source_documents[sources] + units
        pieces = np.zeros_like(units)
        further = units >= self.num_documents[sources]
        piece = self.source_pieces[sources[further]] + units[further] - self.num_documents[sources[further]]
        long = np.searchsorted(self.pieces_before, piece, side="right") - 1
        documents[further] = self.long_documents[long]
        pieces[further] = 1 + piece - self.pieces_before[long]
        files = np.searchsorted(self.file_documents, documents, side="right") - 1
        return files, documents - self.file_documents[files], pieces

    def locate(self, sources: np.ndarray, reads: np.ndarray) -> np.ndarray:
        """The unit that every read ``reads`` (counted over all passes) of sources ``sources`` reads, one per line (as
        `Step.units`)."""
        if not len(sources):
            return np.empty((0, 6), dtype=np.int64)
        first = sources[0]
        if (sources == first).all():
            size = int(self.set_units[first])
            passes, index = np.divmod(reads, size)
            if (passes == passes[0]).all():
                key = int(mix(self.keys[first] + passes[:1].astype(np.uint64))[0])
            else:
                key = mix(self.keys[first] + passes.astype(np.uint64))
            units = permute(index, size, key)
            if self.subsets[first]:
                units = permute(units, self.num_units[first], self.subset_keys[first])
        else:
            passes, index = np.divmod(reads, self.set_units[sources])
            units = permute(index, self.set_units[sources], mix(self.keys[sources] + passes.astype(np.uint64)))
            subset = self.subsets[sources]
            if subset.any():
                units[subset] = permute(
                    units[subset], self.num_units[sources[subset]], self.subset_keys[sources[subset]]
                )
        files, local, pieces = self.documents(sources, units)
        # Fetch document bounds in bulk, once per shard. Avoid a Python
        # object for each document number or offset.
        result = np.empty((len(units), 6), dtype=np.int64)
        result[:, 0], result[:, 1] = sources, files
        if (files == files[0]).all():
            ends = self.shards.index(int(files[0]))
            result[:, 5] = ends[local]
            result[:, 4] = ends[local - 1]
        else:
            order = np.argsort(files, kind="stable")
            groups = np.split(order, np.flatnonzero(np.diff(files[order])) + 1)
            for group in groups:
                ends = self.shards.index(int(files[group[0]]))
                docs = local[group]
                result[group, 5] = ends[docs]
                result[group, 4] = ends[docs - 1]
        result[local == 0, 4] = 0
        result[:, 2] = result[:, 4] + pieces * self.seq_len
        result[:, 3] = np.minimum(result[:, 2] + self.seq_len, result[:, 5])
        return result

    def _draw(self, cursor: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Choose units and release search buffers before packing the step."""
        weights = self.weights
        reads, tokens, mix_start = (np.array(cursor[key]) for key in ("units", "tokens", "mix_start"))
        # The cursor numbers the rest's file within its source.
        rest = np.array(cursor["rest"] or [], dtype=np.int64).reshape(-1, 6)
        rest[:, 1] += self.first_files[rest[:, 0]]
        np.add.at(tokens, rest[:, 0], rest[:, 3] - rest[:, 2])
        budget = self.batch_size * self.seq_len - int((rest[:, 3] - rest[:, 2]).sum())
        # The sources' next units by due time: a unit's source's tokens before it since the mixture last changed,
        # divided by its weight (ties to the first source); sources without weight have none. Every source offers about
        # twice its share of the step, and 4 more units for sources whose share is a unit or two; twice as many if the
        # step would take all of them. These numbers only set how often a step has to locate more units, not which units
        # it takes.
        sources = np.flatnonzero(weights > 0)
        wanted = np.ceil(2.0 * weights[sources] * budget * self.set_units[sources] / self.set_tokens[sources])
        wanted = wanted.astype(np.int64) + 4
        # The units offered but not taken in the plan before, if this one reads on from it.
        units_before, offered = self.offered
        if units_before != cursor["units"]:
            offered = np.empty((0, 6), dtype=np.int64)
        while True:
            have = np.bincount(offered[:, 0], minlength=len(weights))[sources]
            new = np.maximum(wanted - have, 0)
            if len(sources) == 1:
                source = int(sources[0])
                count = int(new[0])
                if count:
                    first = reads[source] + have[0]
                    extra = self.locate(np.full(count, source, dtype=np.int64), np.arange(first, first + count))
                    offered = np.concatenate([offered, extra]) if len(offered) else extra
                ends = np.cumsum(offered[:, 3] - offered[:, 2])
                count = int(np.searchsorted(ends, budget)) + 1
                if count >= len(offered):
                    wanted = 2 * (have + new)
                    continue
                reads[source] += count
                self.offered = (reads.tolist(), offered[count:].copy())
                chosen = offered[:count]
                cut = int(ends[count - 1]) - budget
                break
            firsts = np.repeat(reads[sources] + have, new)
            within = np.arange(new.sum()) - np.repeat(np.cumsum(new) - new, new)
            offered = np.concatenate([offered, self.locate(np.repeat(sources, new), firsts + within)])
            offered = offered[np.argsort(offered[:, 0], kind="stable")]
            owners, lengths = offered[:, 0], offered[:, 3] - offered[:, 2]
            counts = have + new
            before = np.cumsum(lengths) - lengths
            before -= np.repeat(before[np.cumsum(counts) - counts], counts)
            order = np.argsort(due(tokens[owners] + before, mix_start[owners], weights[owners]), kind="stable")
            ends = np.cumsum(lengths[order])
            taken = order[: np.searchsorted(ends, budget) + 1]
            exhausted = np.bincount(owners[taken], minlength=len(weights))[sources] == counts
            if not exhausted.any():
                reads += np.bincount(owners[taken], minlength=len(weights))
                self.offered = (reads.tolist(), np.delete(offered, taken, axis=0))
                chosen = offered[taken]
                cut = int(ends[len(taken) - 1]) - budget
                break
            wanted = np.where(exhausted, 2 * counts, counts)
        # A partially used unit always begins the next step.
        next_rest = chosen[-1].copy()
        next_rest[2] = next_rest[3] - cut
        next_rest[1] -= self.first_files[next_rest[0]]
        chosen[-1, 3] -= cut
        nonempty = chosen[:, 3] > chosen[:, 2]
        if not nonempty.all():
            chosen = chosen[nonempty]
        np.add.at(tokens, chosen[:, 0], chosen[:, 3] - chosen[:, 2])
        units = np.concatenate([rest, chosen]) if len(rest) else chosen.copy()
        return units, reads, tokens, next_rest if cut else None

    def plan(self, cursor: dict) -> tuple["Step", dict]:
        """The step that starts at ``cursor``, and the cursor at the start of the next step."""
        rows, weights = cursor["rows"], self.weights
        units, reads, tokens, next_rest = self._draw(cursor)
        pieces = fill_rows(units[:, 3] - units[:, 2], self.batch_size, self.seq_len)
        # The pieces of every row in a random order.
        shuffled = pieces[np.lexsort((np.random.default_rng([self.seed, rows, 1]).random(len(pieces)), pieces[:, 0]))]
        row_starts = np.searchsorted(shuffled[:, 0], np.arange(self.batch_size + 1))
        # Every source's pieces in the step's rows and their tokens, for the step's metrics.
        piece_sources = units[pieces[:, 1], 0]
        cursor = {
            "rows": rows + self.batch_size,
            "units": reads.tolist(),
            "tokens": tokens.tolist(),
            "mix_start": cursor["mix_start"],
            "rest": next_rest.tolist() if next_rest is not None else None,
            "pieces": np.bincount(piece_sources, minlength=len(weights)).tolist(),
            "piece_tokens": np.bincount(piece_sources, pieces[:, 3], minlength=len(weights)).astype(int).tolist(),
        }
        return Step(units, shuffled[:, 1:], row_starts), cursor

    def progress(self, cursor: dict) -> dict[str, float]:
        """Every source's tokens read, the unique tokens among them (at most its set's), their repetitions, and the
        mean length of its pieces in the rows of the step before ``cursor``; and the same over all sources."""
        unique = [min(tokens, limit) for tokens, limit in zip(cursor["tokens"], self.set_tokens.tolist())]
        metrics = {}
        for name, tokens, unique_tokens, count, piece_tokens in zip(
            self.names, cursor["tokens"], unique, cursor["pieces"], cursor["piece_tokens"]
        ):
            metrics[f"progress/{name}/num_tokens"] = tokens
            metrics[f"progress/{name}/unique_tokens"] = unique_tokens
            metrics[f"progress/{name}/repetitions"] = tokens / unique_tokens if unique_tokens else 0.0
            if count:
                metrics[f"progress/{name}/mean_segment_length"] = piece_tokens / count
        metrics["progress/unique_tokens"] = sum(unique)
        metrics["progress/repetitions"] = sum(cursor["tokens"]) / sum(unique) if sum(unique) else 0.0
        if sum(cursor["pieces"]):
            metrics["progress/mean_segment_length"] = sum(cursor["piece_tokens"]) / sum(cursor["pieces"])
        return metrics

    def inputs(self) -> dict:
        """What the plan depends on, for the ranks to compare and a resumed run to match (`mixture_changed`): every
        source's weight and its files with their tokens and documents, and the tokens of every source's subset with
        what its size depends on (None without repetitions)."""
        files = [
            hashlib.sha256(
                repr([[f.name for f in s.files], np.diff(s.starts).tolist(), np.diff(s.doc_offsets).tolist()]).encode()
            ).hexdigest()[:24]
            for s in self.sources
        ]
        subsets = [
            {
                "units": int(self.set_units[source]),
                "tokens": int(self.set_tokens[source]),
                "settings": self.subset_settings(source),
            }
            if subset
            else None
            for source, subset in enumerate(self.subsets)
        ]
        return {
            "seq_len": self.seq_len,
            "seed": self.seed,
            "sources": {
                name: {"weight": weight, "files": digest}
                for name, weight, digest in zip(self.names, self.weights.tolist(), files)
            },
            "subsets": dict(zip(self.names, subsets)),
        }

    def resume(self, cursor: dict, saved: dict, changed: bool, new_pass: set[str]) -> dict:
        """The cursor of a checkpoint whose sources were ``saved`` (`inputs`), for these sources, matched by name: a
        kept source reads on where it stopped, in the same order; an added one starts at its beginning; a removed one
        drops out, the rest of its unit cut at the step's end too. If the mixture ``changed``, the due times count from
        here. The sources in ``new_pass``, whose units or order changed, start a new pass, without the rest."""
        names = list(saved)
        counts = {key: dict(zip(names, cursor[key])) for key in SOURCE_COUNTS}
        resumed = {key: [counts[key].get(name, 0) for name in self.names] for key in SOURCE_COUNTS}
        if changed:
            resumed["mix_start"] = list(resumed["tokens"])
        for source, name in enumerate(self.names):
            if name in new_pass:
                set_units = int(self.set_units[source])
                resumed["units"][source] = -(-resumed["units"][source] // set_units) * set_units
        rest = cursor["rest"]
        kept = rest is not None and names[rest[0]] in self.names and names[rest[0]] not in new_pass
        resumed["rest"] = [self.names.index(names[rest[0]]), *rest[1:]] if kept else None
        resumed["rows"] = cursor["rows"]
        return resumed


class TokenDataset(StatefulIterableDataset):
    """The rows of the sampler's steps: every rank plans every step, and data rank ``r`` of ``R`` yields rows ``r``,
    ``r + R``, ... of each. The state is the cursor at the start of the current step and the rows of it yielded; at a
    step boundary it is the same on every rank and worker, so a resumed run reads the same rows on any number of GPUs
    and dataloader workers.
    ``eod_mask_token`` (set by the trainer) has no loss where it is the input."""

    def __init__(self, sampler: TokenSampler, document_masking: bool = True, dp_rank: int = 0, dp_size: int = 1):
        super().__init__(dp_rank, dp_size)
        self.sampler = sampler
        self.document_masking = document_masking
        self.eod_mask_token = None
        self.cursor, self.rows_done = sampler.start(), 0
        self.inputs = sampler.inputs()

    def state_dict(self) -> dict:
        epoch = sum(self.cursor["tokens"]) / self.sampler.shards.num_tokens
        return {
            "step": self.cursor["rows"],
            "epoch": epoch,
            "cursor": self.cursor,
            "rows_done": self.rows_done,
            "plan": self.inputs,
        }

    def load_state_dict(self, state_dict: dict):
        if "cursor" not in state_dict:
            raise ValueError(
                f"The checkpoint's data state is not the source sampler's, so the run can't resume it. {SKIP_DATALOADER}"
            )
        if "mix_start" not in state_dict["cursor"]:
            raise ValueError(
                "The checkpoint's data state is from before the sources could change on resume, so the run can't "
                f"resume it. {SKIP_DATALOADER}"
            )
        plan, now = state_dict["plan"], self.inputs
        # Every dataloader worker of every rank loads the state; data rank 0 logs the changes.
        self._setup_world_info()
        log = self.data_rank == 0
        changed = mixture_changed(plan["sources"], now["sources"], log)
        # A kept source whose units (seq_len), order (seed) or subset changed starts a new pass.
        reasons = {name: [] for name in self.sampler.names if name in plan["sources"]}
        for name, why in reasons.items():
            why += [f"{key} {plan[key]} -> {now[key]}" for key in ("seq_len", "seed") if plan[key] != now[key]]
            old, new = (subsets[name] and subsets[name]["tokens"] for subsets in (plan["subsets"], now["subsets"]))
            if old != new:
                why.append(f"subset {f'{old:,} tokens' if old else 'none'} -> {f'{new:,} tokens' if new else 'none'}")
            if why and log:
                get_logger().info(f"Source {name}: new pass ({', '.join(why)})")
        new_pass = {name for name, why in reasons.items() if why}
        self.cursor = self.sampler.resume(state_dict["cursor"], plan["sources"], changed, new_pass)
        self.rows_done = state_dict["rows_done"]

    def sample(self, row: np.ndarray) -> dict:
        """The sample of a row's segments (`Step.row_segments`)."""
        _, files, begins, ends, doc_begins, doc_ends = row.T
        lengths = ends - begins
        # Every segment's tokens, then its document's next token if the document continues.
        more = ends < doc_ends
        maps = [self.sampler.shards.tokens(file) for file in files.tolist()]
        read = zip(maps, begins.tolist(), (ends + more).tolist())
        tokens = np.concatenate([file_tokens[begin:end] for file_tokens, begin, end in read], dtype=np.int64)
        nexts = np.cumsum(lengths + more)[more] - 1
        input_ids = np.delete(tokens, nexts)
        target_ids = np.append(input_ids[1:], 0)
        lasts = np.cumsum(lengths) - 1
        target_ids[lasts[more]] = tokens[nexts]
        # At a document's end a segment predicts the next segment's first token if that starts a document, else nothing.
        unscored = lasts[~more & np.append(begins[1:] != doc_begins[1:], True)]
        target_ids[unscored] = 0
        loss_mask = np.ones(len(input_ids), dtype=bool)
        loss_mask[unscored] = False
        if self.eod_mask_token is not None:
            loss_mask &= input_ids != self.eod_mask_token
        seq_lens = lengths.tolist() if self.document_masking else [self.sampler.seq_len]
        positions = np.arange(self.sampler.seq_len) - np.repeat(np.cumsum(seq_lens) - seq_lens, seq_lens)
        return {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "position_ids": positions,
            "loss_mask": loss_mask,
            "seq_lens": seq_lens,
            "mm_kwargs": None,
            "mm_token_type_ids": None,
        }

    def __iter__(self):
        self._setup_world_info()
        batch_size = self.sampler.batch_size
        while True:
            step, after = self.sampler.plan(self.cursor)
            mine = range(self.data_rank, batch_size, self.data_world_size)
            for i in range(self.rows_done, len(mine)):
                sample = self.sample(step.row_segments(mine[i]))
                if i == len(mine) - 1:
                    self.cursor, self.rows_done = after, 0
                else:
                    self.rows_done = i + 1
                yield sample


# Enough documents per folder to catch shards whose documents end differently, at two token reads each.
SEPARATOR_CHECK_DOCUMENTS = 16


def document_edges(shards: TokenShards, n: int) -> dict[Path, tuple[list[int], list[int]]]:
    """The first and the last tokens of the first ``n`` non-empty documents of each folder, read through the index."""
    edges: dict[Path, tuple[list[int], list[int]]] = {}
    for index, file in enumerate(shards.files):
        firsts, lasts = edges.setdefault(file.parent, ([], []))
        if len(lasts) >= n:
            continue
        tokens, doc_ends = shards.tokens(index), shards.index(index)
        # Skip empty documents, reading only as far as the requested prefix.
        for start in range(0, len(doc_ends), 4096):
            ends = doc_ends[start : start + 4096]
            prev = int(doc_ends[start - 1]) if start else 0
            lengths = np.diff(ends.astype(np.int64), prepend=prev)
            keep = np.flatnonzero(lengths > 0)[: n - len(lasts)]
            stops = ends[keep].astype(np.int64)
            firsts += tokens[stops - lengths[keep]].tolist()
            lasts += tokens[stops - 1].tolist()
            if len(lasts) >= n:
                break
    return {folder: (firsts, lasts) for folder, (firsts, lasts) in edges.items() if lasts}


def special_token_ids(tokenizer: PreTrainedTokenizer) -> set[int]:
    """The tokenizer's special tokens, added ones included: the trainer sets pad to EOS, which drops Qwen's
    ``<|endoftext|>`` from ``all_special_ids``."""
    added = {token for token, added_token in tokenizer.added_tokens_decoder.items() if added_token.special}
    return set(tokenizer.all_special_ids) | added


def detect_separator(shards: TokenShards, tokenizer: PreTrainedTokenizer) -> int | None:
    """The special token all checked documents end with, the separator to mask. None when they start with BOS
    instead: the position that predicts a document's first token then has BOS as input, so there is nothing to mask.
    Anything else fails."""
    edges = document_edges(shards, SEPARATOR_CHECK_DOCUMENTS)
    ends = {token for _, lasts in edges.values() for token in lasts}
    if len(ends) == 1 and ends <= special_token_ids(tokenizer):
        return ends.pop()
    if all(set(firsts) == {tokenizer.bos_token_id} for firsts, _ in edges.values()):
        get_logger().info("The documents start with BOS and end without a separator: eod_mask_loss masks nothing")
        return None
    found = "; ".join(
        f"{folder}: " + ", ".join(f"{tokenizer.decode([token])!r} ({token})" for token in dict.fromkeys(lasts))
        for folder, (_, lasts) in edges.items()
    )
    raise ValueError(
        f"eod_mask_loss: the documents must end with one special token, the separator, but they end with {found}; "
        "tokenize with a separator or set data.eod_mask_loss = false"
    )


def warn_if_no_document_separator(shards: TokenShards, tokenizer: PreTrainedTokenizer) -> None:
    """Warn when the first non-empty document of a folder neither ends with a special token nor starts with BOS:
    prime-rl reads documents as they are, so shards tokenized without a separator run their documents together."""
    special = special_token_ids(tokenizer)
    for folder, ([first], [last]) in document_edges(shards, 1).items():
        if last in special or first == tokenizer.bos_token_id:
            continue
        get_logger().warning(
            f"The documents in {folder} have no separator: the first one ends with token {last} "
            f"({tokenizer.decode([last])!r}), not a special token, and does not start with BOS.\n"
            "The documents run together, so the model will not learn where a document ends and will not learn to "
            "stop.\n"
            "Tokenize again with datatrove's DocumentTokenizer and set eos_token to the tokenizer's end-of-text "
            "token (e.g. <|endoftext|> for Qwen)."
        )


def saved_data_state_from_loader_state(state: dict) -> dict:
    """Extract the dataset cursor and plan from a loaded dataloader state dict."""
    workers = state["_snapshot"]["_worker_snapshots"]
    return next(iter(workers.values()))["dataset_state"]["dataset"]


def saved_data_state(directory: Path) -> dict:
    """The data state in a checkpoint's dataloader files in ``directory``: at a step boundary, every worker of every
    rank saves the same cursor and plan, so the first worker's of rank 0."""
    return saved_data_state_from_loader_state(torch.load(directory / "rank_0.pt", weights_only=True))


def setup_token_dataset(
    config: PretrainDataConfig,
    *,
    dp_rank: int,
    dp_size: int,
    cache_dir: Path | None = None,
    max_steps: int | None = None,
    resume: tuple[dict, int] | None = None,
) -> TokenDataset:
    """``resume``: the data state of the checkpoint a run resumes from (`saved_data_state`) and its step, which size
    the subsets (`TokenSampler.resize_subsets`)."""
    raise_open_files_limit()
    sources = [TokenShards([source.path]) for source in config.source]
    for source, shards in zip(config.source, sources):
        if shards.num_tokens == 0:
            raise ValueError(f"Source {source.name} ({source.path}) has no tokens")
    # The sources' weights, or else their natural shares.
    weights = [s.weight if s.weight is not None else shards.num_tokens for s, shards in zip(config.source, sources)]
    repetitions = [source.repetitions for source in config.source]
    sampler = TokenSampler(
        [source.name for source in config.source],
        sources,
        weights,
        repetitions,
        config.batch_size,
        config.seq_len,
        config.seed,
        max_steps,
        cache_dir,
        resume,
    )
    for index, (name, shards) in enumerate(zip(sampler.names, sources)):
        set_tokens = int(sampler.set_tokens[index])
        times = sampler.run_tokens[index] / set_tokens if sampler.run_tokens is not None else None
        times = repetitions[index] if repetitions[index] is not None else times
        get_logger().info(
            f"Source {name}: share {sampler.weights[index]:.4g}, {shards.num_tokens:,} tokens, "
            f"{set_tokens:,} used, repetitions {f'{times:.3g}' if times is not None else '(no max_steps)'}"
            f"{' (given)' if repetitions[index] is not None else ''}"
        )
    return TokenDataset(sampler, config.document_masking, dp_rank=dp_rank, dp_size=dp_size)


def check_ranks_see_same_data(sampler: TokenSampler) -> None:
    """Raise unless every rank of the default group sees the same plan inputs (`TokenSampler.inputs`) and folders: a
    node that sees other files, tokens or documents would plan other steps and train on rows that overlap or miss the
    others'."""
    view = repr([sampler.inputs(), [str(path) for path in sampler.shards.paths]])
    seen = all_gather_bytes(json.dumps([hashlib.sha256(view.encode()).hexdigest(), socket.gethostname()]).encode())
    views = {}
    for rank, (digest, host) in enumerate(map(json.loads, seen)):
        views.setdefault(digest, []).append(f"{rank} ({host})")
    if len(views) > 1:
        raise RuntimeError(
            "Ranks see different data (files, tokens or documents of the sources) and would plan different steps. "
            f"Each group sees one view: {' | '.join('ranks ' + ', '.join(ranks) for ranks in views.values())}. "
            "Likely a folder is still being written, or a node has a stale NFS view of it."
        )
