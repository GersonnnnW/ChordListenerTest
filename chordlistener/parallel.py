"""Splitting numpy work over the processor's cores.

numpy lets go of Python's lock inside its heavy routines (FFTs, sorting,
arithmetic on large arrays), so plain threads are enough. Small blocks also
stay in the processor's cache, which makes them quicker even on one core.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable


def workers() -> int:
    """Threads per analysis: CL_MODEL_THREADS when set (as for the neural networks), else up to four."""
    limit = int(os.environ.get("CL_MODEL_THREADS", "0"))
    return limit if limit > 0 else min(4, os.cpu_count() or 1)


def in_blocks(work: Callable[[int, int], None], total: int, size: int) -> None:
    """Call work(start, stop) for consecutive blocks of 0..total, several at a time."""
    starts = range(0, total, size)
    threads = min(workers(), len(starts))
    if threads <= 1:
        for start in starts:
            work(start, min(start + size, total))
        return
    with ThreadPoolExecutor(threads) as pool:
        for _ in pool.map(lambda start: work(start, min(start + size, total)), starts):
            pass  # looping over the results passes on any error
