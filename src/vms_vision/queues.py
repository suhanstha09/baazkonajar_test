"""Bounded queues for the vision pipeline.

Stage 1 implementation.

Hard rules:

- Every queue is bounded.
- Per-camera frame queues are latest-frame-wins: a full queue evicts the oldest
  packet so consumers always see the freshest frame.
- OCR crops coalesce per ``(camera_id, track_id)`` and keep the higher-quality
  pending crop instead of growing a backlog.
- ``close()`` wakes blocked consumers; they can drain remaining items and then
  receive :class:`QueueClosedError`.

This module is stdlib-only and has no camera/model/OCR/config imports, so it can
be unit-tested without a GPU or network. See
``docs/vision-pipeline/03-runtime-queues-and-gpu.md``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Hashable
from enum import Enum
from typing import Generic, TypeVar

__all__ = [
    "BoundedQueue",
    "CoalescingQueue",
    "LatestFrameQueue",
    "PutStatus",
    "QueueClosedError",
    "QueueEmptyError",
]

T = TypeVar("T")


class QueueClosedError(RuntimeError):
    """Raised when a consumer waits on a closed queue with no items left."""


class QueueEmptyError(RuntimeError):
    """Raised by non-blocking/timeout gets when no item is available."""


class PutStatus(str, Enum):
    """Outcome of a ``put`` call, used for counters and tests."""

    INSERTED = "inserted"
    REPLACED = "replaced"
    COALESCED = "coalesced"
    EVICTED = "evicted"
    DROPPED = "dropped"
    CLOSED = "closed"


class LatestFrameQueue(Generic[T]):
    """A tiny latest-frame-wins queue (default ``maxsize=2``).

    Producers never block. If the queue is full, the oldest packet is evicted
    synchronously and counted as a stale drop. Consumers can either take the
    newest packet and discard superseded ones (``get_latest``) or wait for the
    next packet.
    """

    def __init__(self, maxsize: int = 2, *, name: str = "frames") -> None:
        if not isinstance(maxsize, int) or isinstance(maxsize, bool) or maxsize < 1:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize = maxsize
        self._name = name
        self._items: deque[T] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped = 0
        self._superseded = 0
        self._put_count = 0
        self._last_put_monotonic: float | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def put(self, item: T) -> PutStatus:
        """Insert ``item`` without blocking, evicting the oldest if full."""

        with self._condition:
            if self._closed:
                return PutStatus.CLOSED
            if len(self._items) >= self._maxsize:
                self._items.popleft()
                self._dropped += 1
            self._items.append(item)
            self._put_count += 1
            self._last_put_monotonic = time.monotonic()
            self._condition.notify()
            return PutStatus.INSERTED

    def get_latest(self, timeout: float | None = None) -> T:
        """Return the newest packet and discard older superseded packets.

        Raises :class:`QueueEmptyError` on timeout and
        :class:`QueueClosedError` when the queue is closed and empty.
        """

        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            while not self._items and not self._closed:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise QueueEmptyError(f"queue {self._name!r} is empty")
                    self._condition.wait(remaining)
            if not self._items:
                raise QueueClosedError(f"queue {self._name!r} is closed")
            latest = self._items[-1]
            if len(self._items) > 1:
                self._superseded += len(self._items) - 1
            self._items.clear()
            return latest

    def try_get_latest(self) -> T | None:
        """Return the newest packet if one is available, else ``None``."""

        with self._condition:
            if not self._items:
                return None
            latest = self._items[-1]
            if len(self._items) > 1:
                self._superseded += len(self._items) - 1
            self._items.clear()
            return latest

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def depth(self) -> int:
        with self._condition:
            return len(self._items)

    @property
    def dropped_count(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def superseded_count(self) -> int:
        with self._condition:
            return self._superseded

    @property
    def put_count(self) -> int:
        with self._condition:
            return self._put_count

    @property
    def last_put_monotonic(self) -> float | None:
        with self._condition:
            return self._last_put_monotonic

    def __len__(self) -> int:
        return self.depth

    def __repr__(self) -> str:
        return (
            f"LatestFrameQueue(name={self._name!r}, maxsize={self._maxsize}, "
            f"depth={self.depth}, dropped={self.dropped_count})"
        )


class BoundedQueue(Generic[T]):
    """A bounded FIFO queue with an explicit drop policy.

    By default the oldest item is dropped when full (``drop_oldest=True``).
    Set ``drop_oldest=False`` to reject new items instead. Every drop is
    counted; producers never block.
    """

    def __init__(
        self,
        maxsize: int,
        *,
        name: str = "queue",
        drop_oldest: bool = True,
    ) -> None:
        if not isinstance(maxsize, int) or isinstance(maxsize, bool) or maxsize < 1:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize = maxsize
        self._name = name
        self._drop_oldest = drop_oldest
        self._items: deque[T] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped = 0
        self._put_count = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def put(self, item: T) -> PutStatus:
        with self._condition:
            if self._closed:
                return PutStatus.CLOSED
            if len(self._items) >= self._maxsize:
                if not self._drop_oldest:
                    self._dropped += 1
                    return PutStatus.DROPPED
                self._items.popleft()
                self._dropped += 1
                status = PutStatus.REPLACED
            else:
                status = PutStatus.INSERTED
            self._items.append(item)
            self._put_count += 1
            self._condition.notify()
            return status

    def get(self, timeout: float | None = None) -> T:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            while not self._items and not self._closed:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise QueueEmptyError(f"queue {self._name!r} is empty")
                    self._condition.wait(remaining)
            if not self._items:
                raise QueueClosedError(f"queue {self._name!r} is closed")
            return self._items.popleft()

    def get_nowait(self) -> T:
        with self._condition:
            if not self._items:
                if self._closed:
                    raise QueueClosedError(f"queue {self._name!r} is closed")
                raise QueueEmptyError(f"queue {self._name!r} is empty")
            return self._items.popleft()

    def try_get(self) -> T | None:
        with self._condition:
            return self._items.popleft() if self._items else None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def depth(self) -> int:
        with self._condition:
            return len(self._items)

    @property
    def dropped_count(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def put_count(self) -> int:
        with self._condition:
            return self._put_count

    def __len__(self) -> int:
        return self.depth

    def __repr__(self) -> str:
        return (
            f"BoundedQueue(name={self._name!r}, maxsize={self._maxsize}, "
            f"depth={self.depth}, dropped={self.dropped_count})"
        )


class CoalescingQueue(Generic[T]):
    """A bounded queue that coalesces pending items sharing a key.

    Used by the plate/OCR path: while a crop for ``(camera_id, track_id)`` is
    waiting, a newer crop for the same track replaces it only when its
    ``score`` is higher. When the queue is full, the weakest pending item is
    evicted if the new item is better; otherwise the new item is dropped.

    Items are removed from the queue when handed to a worker, so an in-flight
    item is never evicted by coalescing.
    """

    def __init__(
        self,
        maxsize: int,
        *,
        key: Callable[[T], Hashable],
        score: Callable[[T], float],
        name: str = "coalescing",
    ) -> None:
        if not isinstance(maxsize, int) or isinstance(maxsize, bool) or maxsize < 1:
            raise ValueError("maxsize must be a positive integer")
        self._maxsize = maxsize
        self._key = key
        self._score = score
        self._name = name
        self._items: dict[Hashable, T] = {}
        self._order: deque[Hashable] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._coalesced = 0
        self._replaced = 0
        self._evicted = 0
        self._dropped = 0
        self._put_count = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def put(self, item: T) -> PutStatus:
        with self._condition:
            if self._closed:
                return PutStatus.CLOSED
            item_key = self._key(item)
            item_score = float(self._score(item))
            if item_key in self._items:
                existing = self._items[item_key]
                self._coalesced += 1
                if item_score > float(self._score(existing)):
                    self._items[item_key] = item
                    self._replaced += 1
                    return PutStatus.REPLACED
                return PutStatus.COALESCED

            if len(self._items) >= self._maxsize:
                weakest_key = min(
                    self._order, key=lambda key: float(self._score(self._items[key]))
                )
                weakest_score = float(self._score(self._items[weakest_key]))
                if item_score <= weakest_score:
                    self._dropped += 1
                    return PutStatus.DROPPED
                del self._items[weakest_key]
                self._order.remove(weakest_key)
                self._evicted += 1
                status = PutStatus.EVICTED
            else:
                status = PutStatus.INSERTED

            self._items[item_key] = item
            self._order.append(item_key)
            self._put_count += 1
            self._condition.notify()
            return status

    def get(self, timeout: float | None = None) -> T:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._condition:
            while not self._order and not self._closed:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise QueueEmptyError(f"queue {self._name!r} is empty")
                    self._condition.wait(remaining)
            if not self._order:
                raise QueueClosedError(f"queue {self._name!r} is closed")
            item_key = self._order.popleft()
            return self._items.pop(item_key)

    def get_nowait(self) -> T:
        with self._condition:
            if not self._order:
                if self._closed:
                    raise QueueClosedError(f"queue {self._name!r} is closed")
                raise QueueEmptyError(f"queue {self._name!r} is empty")
            item_key = self._order.popleft()
            return self._items.pop(item_key)

    def try_get(self) -> T | None:
        with self._condition:
            if not self._order:
                return None
            item_key = self._order.popleft()
            return self._items.pop(item_key)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def depth(self) -> int:
        with self._condition:
            return len(self._order)

    @property
    def coalesced_count(self) -> int:
        with self._condition:
            return self._coalesced

    @property
    def replaced_count(self) -> int:
        with self._condition:
            return self._replaced

    @property
    def evicted_count(self) -> int:
        with self._condition:
            return self._evicted

    @property
    def dropped_count(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def put_count(self) -> int:
        with self._condition:
            return self._put_count

    def __len__(self) -> int:
        return self.depth

    def __repr__(self) -> str:
        return (
            f"CoalescingQueue(name={self._name!r}, maxsize={self._maxsize}, "
            f"depth={self.depth}, coalesced={self.coalesced_count}, "
            f"dropped={self.dropped_count})"
        )
