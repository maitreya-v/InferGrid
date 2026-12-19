"""Bounded, non-preemptive admission for one inference backend."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Event, Lock
from time import perf_counter_ns

from . import DEFAULT_AGING_MS, POLICIES


PREFILL_NS = 110_000
DEFAULT_DECODE_NS = 4_400_000


def estimate_cost_ns(prompt, output_limit):
    """Approximate marginal work from the local Qwen length experiments."""
    # Four characters per input token is a rough English-text heuristic.
    # Treat the output cap as an upper bound. Never inspect benchmark labels.
    input_tokens = (len(prompt) + 3) // 4
    return input_tokens * PREFILL_NS + output_limit * DEFAULT_DECODE_NS


class QueueFull(Exception):
    """All inference slots and waiting positions are occupied."""


@dataclass(eq=False)
class _Ticket:
    queued_ns: int
    cost_ns: int
    ready: Event = field(default_factory=Event)
    admitted_ns: int = 0


class Scheduler:
    def __init__(self, concurrency, queue_size, policy="fifo", aging_ms=DEFAULT_AGING_MS):
        if concurrency < 1 or queue_size < 0:
            raise ValueError("Need positive concurrency and a nonnegative queue size")
        if policy not in POLICIES or aging_ms <= 0:
            raise ValueError("Unknown policy or nonpositive aging interval")
        self.policy = policy
        self.aging_ms = aging_ms if policy == "sjf-aging" else None
        self.concurrency = concurrency
        self.queue_size = queue_size
        self._lock = Lock()
        self._active = 0
        self._waiting = deque()
        self._rejected = 0
        self._expired = 0

    def snapshot(self):
        with self._lock:
            return dict(policy=self.policy, aging_ms=self.aging_ms,
                        concurrency=self.concurrency, queue_size=self.queue_size,
                        active=self._active, waiting=len(self._waiting),
                        rejected=self._rejected, expired=self._expired)

    def _acquire(self, timeout, cost_ns):
        with self._lock:
            if self._active < self.concurrency:
                self._active += 1
                return 0
            if len(self._waiting) >= self.queue_size:
                self._rejected += 1
                raise QueueFull
            ticket = _Ticket(perf_counter_ns(), cost_ns)
            self._waiting.append(ticket)

        if not ticket.ready.wait(timeout):
            with self._lock:
                # Release may have handed us a slot just as the timeout fired.
                if not ticket.ready.is_set():
                    self._waiting.remove(ticket)
                    self._expired += 1
                    raise TimeoutError("Gateway queue wait expired")
        return ticket.admitted_ns - ticket.queued_ns

    def _next(self, now):
        if self.policy == "fifo":
            return self._waiting.popleft()

        def score(ticket):
            if self.aging_ms is None:
                return ticket.cost_ns
            # Multiply by the remaining fraction of the aging window. We can
            # omit the common denominator and compare the products as integers.
            remaining = self.aging_ms * 1_000_000 - (now - ticket.queued_ns)
            return ticket.cost_ns * max(0, remaining)

        # The queue is bounded. A stable scan handles changing priorities and
        # preserves arrival order for equal costs and fully aged requests.
        ticket = min(self._waiting, key=score)
        self._waiting.remove(ticket)
        return ticket

    def _release(self):
        with self._lock:
            if self._waiting:
                # Transfer ownership directly. A new arrival cannot steal this slot.
                now = perf_counter_ns()
                ticket = self._next(now)
                ticket.admitted_ns = now
                ticket.ready.set()
            else:
                self._active -= 1

    @contextmanager
    def slot(self, timeout=60, *, cost_ns=0):
        wait_ns = self._acquire(timeout, cost_ns)
        try:
            yield wait_ns
        finally:
            self._release()
