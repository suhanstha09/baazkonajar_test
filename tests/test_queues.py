"""Stage 1 bounded-queue tests: eviction, coalescing, close semantics."""

from __future__ import annotations

import threading
import time

import pytest

from vms_vision.queues import (
    BoundedQueue,
    CoalescingQueue,
    LatestFrameQueue,
    PutStatus,
    QueueClosedError,
    QueueEmptyError,
)


def test_latest_frame_queue_evicts_oldest():
    queue = LatestFrameQueue(2, name="cam1")
    assert queue.put(1) is PutStatus.INSERTED
    assert queue.put(2) is PutStatus.INSERTED
    assert queue.put(3) is PutStatus.INSERTED
    assert queue.depth == 2
    assert queue.dropped_count == 1
    assert queue.get_latest(timeout=0) == 3
    assert queue.depth == 0
    assert queue.superseded_count == 1


def test_latest_frame_queue_timeout_and_close():
    queue = LatestFrameQueue(2)
    with pytest.raises(QueueEmptyError):
        queue.get_latest(timeout=0.01)
    queue.close()
    with pytest.raises(QueueClosedError):
        queue.get_latest(timeout=0)
    assert queue.put(1) is PutStatus.CLOSED


def test_latest_frame_close_unblocks_consumer():
    queue = LatestFrameQueue(2)
    result: list[BaseException] = []
    started = threading.Event()

    def consumer():
        started.set()
        try:
            queue.get_latest()
        except BaseException as exc:  # noqa: BLE001 - test captures sentinel
            result.append(exc)

    thread = threading.Thread(target=consumer)
    thread.start()
    assert started.wait(1.0)
    time.sleep(0.02)
    queue.close()
    thread.join(1.0)
    assert not thread.is_alive()
    assert len(result) == 1
    assert isinstance(result[0], QueueClosedError)


def test_bounded_queue_drops_oldest_by_default():
    queue = BoundedQueue(2, name="events")
    assert queue.put("a") is PutStatus.INSERTED
    assert queue.put("b") is PutStatus.INSERTED
    assert queue.put("c") is PutStatus.REPLACED
    assert queue.dropped_count == 1
    assert queue.get(timeout=0) == "b"
    assert queue.get(timeout=0) == "c"


def test_bounded_queue_can_reject_new_items():
    queue = BoundedQueue(2, name="events", drop_oldest=False)
    queue.put("a")
    queue.put("b")
    assert queue.put("c") is PutStatus.DROPPED
    assert queue.dropped_count == 1
    assert queue.get(timeout=0) == "a"
    assert queue.get(timeout=0) == "b"


def test_bounded_queue_close_unblocks_consumer():
    queue = BoundedQueue(2)
    result: list[BaseException] = []
    thread = threading.Thread(
        target=lambda: result.append(_consume_closed(queue))
    )
    thread.start()
    time.sleep(0.02)
    queue.close()
    thread.join(1.0)
    assert isinstance(result[0], QueueClosedError)


def _consume_closed(queue: BoundedQueue) -> BaseException:
    try:
        queue.get()
    except BaseException as exc:  # noqa: BLE001 - test captures sentinel
        return exc
    raise AssertionError("expected QueueClosedError")


def test_coalescing_queue_keeps_better_pending_crop():
    queue = CoalescingQueue(
        4,
        key=lambda item: item["key"],
        score=lambda item: item["score"],
    )
    assert queue.put({"key": "a", "score": 1}) is PutStatus.INSERTED
    assert queue.put({"key": "a", "score": 2}) is PutStatus.REPLACED
    assert queue.coalesced_count == 1
    assert queue.replaced_count == 1
    assert queue.get(timeout=0)["score"] == 2


def test_coalescing_queue_keeps_existing_when_new_is_worse():
    queue = CoalescingQueue(
        4,
        key=lambda item: item["key"],
        score=lambda item: item["score"],
    )
    queue.put({"key": "a", "score": 2})
    assert queue.put({"key": "a", "score": 1}) is PutStatus.COALESCED
    assert queue.get(timeout=0)["score"] == 2


def test_coalescing_queue_evicts_weakest_when_full():
    queue = CoalescingQueue(
        2,
        key=lambda item: item["key"],
        score=lambda item: item["score"],
    )
    queue.put({"key": "a", "score": 1})
    queue.put({"key": "b", "score": 2})
    assert queue.put({"key": "c", "score": 3}) is PutStatus.EVICTED
    assert queue.depth == 2
    assert queue.evicted_count == 1
    assert queue.get(timeout=0)["key"] == "b"
    assert queue.get(timeout=0)["key"] == "c"


def test_coalescing_queue_drops_weak_new_item_when_full():
    queue = CoalescingQueue(
        2,
        key=lambda item: item["key"],
        score=lambda item: item["score"],
    )
    queue.put({"key": "a", "score": 5})
    queue.put({"key": "b", "score": 6})
    assert queue.put({"key": "c", "score": 1}) is PutStatus.DROPPED
    assert queue.dropped_count == 1
    assert queue.depth == 2


def test_latest_frame_queue_stays_bounded_under_concurrent_burst():
    queue = LatestFrameQueue(2)
    total = 4000
    threads = []

    def producer(offset: int):
        for index in range(total // 4):
            queue.put(offset + index)

    for index in range(4):
        thread = threading.Thread(target=producer, args=(index * 10000,))
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join(2.0)
        assert not thread.is_alive()

    assert queue.depth <= 2
    assert queue.put_count == total
    assert queue.dropped_count == total - queue.depth
    queue.close()


def test_coalescing_queue_stays_bounded_under_burst():
    queue = CoalescingQueue(
        8,
        key=lambda item: item["key"],
        score=lambda item: item["score"],
    )
    for index in range(1000):
        queue.put({"key": index % 32, "score": float(index % 7)})
    assert queue.depth <= 8
    assert queue.coalesced_count > 0
    assert queue.put_count + queue.coalesced_count + queue.dropped_count == 1000
