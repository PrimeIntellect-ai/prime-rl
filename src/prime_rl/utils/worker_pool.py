import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def drain(items: list[T]) -> Iterator[T]:
    """Consume a list in order, releasing each reference as it is yielded."""
    items.reverse()
    while items:
        yield items.pop()


def bounded_map(
    executor: ThreadPoolExecutor, map_fn: Callable[[T], R], items: Iterable[T], max_in_flight: int
) -> Iterator[R]:
    """Ordered executor map with backpressure on submitted tasks and their results."""
    pending: deque[Future[R]] = deque()
    try:
        for item in items:
            pending.append(executor.submit(map_fn, item))
            if len(pending) >= max_in_flight:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


class DataWait:
    """Wall time the caller spends getting batches, excluding time spent processing them."""

    def __init__(self):
        self.seconds = 0.0

    def measure(self, batches: Iterable[T]) -> Iterator[T]:
        start = time.perf_counter()
        for batch in batches:
            self.seconds += time.perf_counter() - start
            yield batch
            start = time.perf_counter()


class WorkerPool:
    """Persistent background threads that map a function over an iterator in order, or the calling thread when ``num_workers`` is 0.

    ``map_fn`` runs concurrently on up to ``num_workers`` threads, so it must be thread-safe.
    """

    def __init__(self, num_workers: int):
        self.num_workers = num_workers
        self.executor: ThreadPoolExecutor | None = None
        if num_workers > 0:
            # Threads share the trainer's memory, so items and results pass by reference: no pickling,
            # no /dev/shm copies, and no forked copy-on-write memory, unlike worker processes.
            self.executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="worker-pool")

    def __call__(self, map_fn: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
        """Yield ``map_fn(item)`` in input order, with at most ``2 * num_workers`` items submitted but not yet yielded.

        The factor 2 plays the role of torch DataLoader's ``prefetch_factor`` (batches loaded ahead per worker),
        hard-coded to its torch default for simplicity. Any bound above ``num_workers`` keeps every worker busy while
        the caller holds a result; the extra slack absorbs items that take unusually long.
        """
        if self.executor is None:
            yield from map(map_fn, items)
            return
        yield from bounded_map(self.executor, map_fn, items, 2 * self.num_workers)

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
