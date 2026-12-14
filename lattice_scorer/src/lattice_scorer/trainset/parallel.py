"""Ordered chunk processing in spawn worker processes (INTENT M004 SC3, E1).

The parent produces chunks in a fixed order; ``OrderedPool.map`` runs them
in ``workers`` spawn processes (or in-process for one worker) and yields
``(chunk, result)`` strictly in submission order, so the consumer sees the
same sequence for every worker count. At most ``max_inflight`` chunks are
submitted ahead of the consumer, which bounds memory. Each worker runs
``initializer(*initargs)`` once (for example loading the normalizer and the
Mozc dictionary). Closing a ``map`` generator (or an exception in the
consumer) cancels its pending chunks; ``close`` shuts the pool down.

The ``spawn`` start method is used on every platform: no torch threads,
dictionaries, or other parent state are inherited through ``fork``.
"""

from __future__ import annotations

import multiprocessing
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, TypeVar

__all__ = ["OrderedPool"]

C = TypeVar("C")
R = TypeVar("R")


class OrderedPool:
    """``workers`` spawn processes (none for one worker) that keep chunk order; use as a context manager.

    The pool lives for the whole ``with`` block, so each worker runs
    ``initializer(*initargs)`` once even across several ``map`` calls.
    """

    def __init__(
        self,
        workers: int,
        *,
        initializer: Callable[..., None] | None = None,
        initargs: tuple[Any, ...] = (),
        max_inflight: int | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.workers = workers
        self.max_inflight = max_inflight if max_inflight is not None else 4 * workers
        if self.max_inflight < 1:
            raise ValueError("max_inflight must be positive")
        self._pool: ProcessPoolExecutor | None = None
        if workers > 1:
            self._pool = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initializer,
                initargs=initargs,
            )

    def __enter__(self) -> OrderedPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def map(self, process: Callable[[C], R], chunks: Iterable[C]) -> Iterator[tuple[C, R]]:
        """Yield ``(chunk, process(chunk))`` in chunk order.

        With one worker ``process`` runs in this process (``initializer`` is
        not called: the caller already holds the resources); otherwise it
        must be a picklable module-level function. Closing the generator
        cancels the chunks still pending.
        """
        if self._pool is None:
            for chunk in chunks:
                yield chunk, process(chunk)
            return
        pool = self._pool
        pending: deque[tuple[C, Future[R]]] = deque()
        source = iter(chunks)
        exhausted = False
        try:
            while True:
                while not exhausted and len(pending) < self.max_inflight:
                    try:
                        chunk = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.append((chunk, pool.submit(process, chunk)))
                if not pending:
                    return
                chunk, future = pending.popleft()
                yield chunk, future.result()
        finally:
            for _, future in pending:
                future.cancel()
