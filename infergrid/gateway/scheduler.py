"""Bounded FIFO admission for one inference backend."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Event, Lock
from time import perf_counter_ns


class QueueFull(Exception):
    """All inference slots and waiting positions are occupied."""


@dataclass
class _Ticket:
    ready: Event = field(default_factory=Event)
    admitted_ns: int = 0


class Scheduler:
    def __init__(self, concurrency, queue_size):
        if concurrency < 1 or queue_size < 0:
            raise ValueError("Need positive concurrency and a nonnegative queue size")
        self.concurrency = concurrency
        self.queue_size = queue_size
        self._lock = Lock()
        self._active = 0
        self._waiting = deque()
        self._rejected = 0
        self._expired = 0

    def snapshot(self):
        with self._lock:
            return dict(policy="fifo", concurrency=self.concurrency, queue_size=self.queue_size,
                        active=self._active, waiting=len(self._waiting),
                        rejected=self._rejected, expired=self._expired)

    def _acquire(self, timeout):
        with self._lock:
            if self._active < self.concurrency:
                self._active += 1
                return 0
            if len(self._waiting) >= self.queue_size:
                self._rejected += 1
                raise QueueFull
            ticket = _Ticket()
            queued = perf_counter_ns()
            self._waiting.append(ticket)

        if not ticket.ready.wait(timeout):
            with self._lock:
                # Release may have handed us a slot just as the timeout fired.
                if not ticket.ready.is_set():
                    self._waiting.remove(ticket)
                    self._expired += 1
                    raise TimeoutError("Gateway queue wait expired")
        return ticket.admitted_ns - queued

    def _release(self):
        with self._lock:
            if self._waiting:
                # Transfer ownership directly. A new arrival cannot steal this slot.
                ticket = self._waiting.popleft()
                ticket.admitted_ns = perf_counter_ns()
                ticket.ready.set()
            else:
                self._active -= 1

    @contextmanager
    def slot(self, timeout=60):
        wait_ns = self._acquire(timeout)
        try:
            yield wait_ns
        finally:
            self._release()
