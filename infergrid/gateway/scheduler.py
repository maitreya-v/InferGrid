"""Bounded, non-preemptive admission for one inference backend."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from heapq import heapify, heapreplace
from threading import Event, Lock
from time import monotonic, perf_counter_ns

from .controls import Cancelled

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


class WaitLimit(Exception):
    """Queue budget exhausted before dispatch."""


class Infeasible(Exception):
    """Estimated completion would miss the requested deadline."""


@dataclass(eq=False)
class _Ticket:
    queued_ns: int
    cost_ns: int
    deadline_ns: int | None = None
    tenant: str = "default"
    ready: Event = field(default_factory=Event)
    admitted_ns: int = 0
    cutoff_ns: int | None = None
    limited: bool = False


class Scheduler:
    def __init__(self, concurrency, queue_size, policy="fifo", aging_ms=DEFAULT_AGING_MS, *, predictive=False, max_queue_ms=None):
        if concurrency < 1 or queue_size < 0:
            raise ValueError("Need positive concurrency and a nonnegative queue size")
        if policy not in POLICIES or aging_ms <= 0:
            raise ValueError("Unknown policy or nonpositive aging interval")
        if predictive and policy == "fair":
            raise ValueError("Fair scheduling cannot predict future tenant order")
        self._rotation = deque()
        self.policy = policy
        self.aging_ms = aging_ms if policy == "sjf-aging" else None
        if max_queue_ms is not None and not 1 <= max_queue_ms <= 60000:
            raise ValueError("Queue wait limit must be between 1 and 60000 ms")
        self.max_queue_ms = max_queue_ms
        self.concurrency = concurrency
        self.capacity = concurrency
        self._limited = 0
        self.queue_size = queue_size
        self._lock = Lock()
        self.predictive = predictive
        self._active = set()
        self._infeasible = 0
        self._waiting = deque()
        self._rejected = 0
        self._expired = 0

    def snapshot(self):
        with self._lock:
            return dict(policy=self.policy, aging_ms=self.aging_ms,
                        concurrency=self.concurrency, queue_size=self.queue_size,
                        active=len(self._active), predictive=self.predictive, infeasible=self._infeasible,
                        waiting=len(self._waiting), capacity=self.capacity,
                        max_queue_ms=self.max_queue_ms, limited=self._limited,
                        pending_work_seconds=sum(t.cost_ns for t in self._waiting) / 1e9,
                        rejected=self._rejected, expired=self._expired)

    def _feasible(self, candidate, now):
        if len(self._active) < self.capacity:
            return now + candidate.cost_ns <= candidate.deadline_ns
        # Simulate non-preemptive handoffs across slots. A forecast uses only
        # current demand. Future arrivals and rate changes can invalidate it.
        free = [max(now, t.admitted_ns + t.cost_ns) for t in self._active]
        # During scale-in, retiring slots must drain before replacement.
        free = sorted(free)[-self.capacity:]
        heapify(free)
        pending = [*self._waiting, candidate]
        while True:
            start = free[0]
            job = min(pending, key=lambda t: self._score(t, start))
            if job is candidate:
                return start + job.cost_ns <= job.deadline_ns
            heapreplace(free, start + job.cost_ns)
            pending.remove(job)

    def _acquire(self, timeout, cost_ns, budget_ms, tenant, cancel):
        with self._lock:
            busy = len(self._active) >= self.capacity
            if busy and len(self._waiting) >= self.queue_size:
                self._rejected += 1
                raise QueueFull
            now = perf_counter_ns() if busy or self.predictive or budget_ms else 0
            ticket = _Ticket(now, cost_ns, now + budget_ms * 1_000_000 if budget_ms else None, tenant)
            if self.capacity and self.predictive and budget_ms and not self._feasible(ticket, now):
                self._infeasible += 1
                raise Infeasible
            if not busy:
                ticket.admitted_ns = now
                self._active.add(ticket)
                return ticket
            if self.max_queue_ms is not None:
                wait_ms = min(self.max_queue_ms, budget_ms or self.max_queue_ms)
                ticket.cutoff_ns = now + wait_ms * 1_000_000
            self._waiting.append(ticket)
            if self.policy == "fair" and tenant not in self._rotation:
                self._rotation.append(tenant)

        deadline = monotonic() + timeout
        while not ticket.ready.is_set():
            remaining = deadline - monotonic()
            if ticket.cutoff_ns is not None:
                remaining = min(remaining, (ticket.cutoff_ns - perf_counter_ns()) / 1e9)
            stopped = cancel and cancel.event.is_set()
            if not stopped and remaining > 0:
                ticket.ready.wait(min(.05, remaining) if cancel else remaining)
                continue
            with self._lock:
                if ticket.ready.is_set():
                    break
                self._remove(ticket)
                if stopped:
                    raise Cancelled
                if ticket.cutoff_ns is not None and perf_counter_ns() >= ticket.cutoff_ns:
                    self._limited += 1
                    raise WaitLimit
                self._expired += 1
                raise TimeoutError("Gateway queue wait expired")
        return ticket

    def _remove(self, ticket, served=False):
        self._waiting.remove(ticket)
        if self.policy == "fair":
            if not any(t.tenant == ticket.tenant for t in self._waiting):
                self._rotation.remove(ticket.tenant)
            elif served:
                self._rotation.rotate(-1)

    def _score(self, ticket, now):
        if self.policy == "fair":
            return ticket.tenant != self._rotation[0]
        if self.policy == "fifo":
            return ticket.queued_ns
        if self.policy == "edf":
            return ticket.deadline_ns if ticket.deadline_ns is not None else float("inf")
        if self.aging_ms is None:
            return ticket.cost_ns
        remaining = self.aging_ms * 1_000_000 - (now - ticket.queued_ns)
        return ticket.cost_ns * max(0, remaining)

    def _release(self, previous):
        with self._lock:
            self._active.remove(previous)
            self._admit()

    def resize(self, capacity):
        """Wake waiters on scale-out. Already running streams drain on scale-in."""
        with self._lock:
            self.capacity = min(self.concurrency, max(0, capacity))
            self._admit()

    def _admit(self):
        while self._waiting and len(self._active) < self.capacity:
            now = perf_counter_ns()
            ticket = min(self._waiting, key=lambda t: self._score(t, now))
            self._remove(ticket, served=True)
            ticket.admitted_ns = now
            if ticket.cutoff_ns is not None and now >= ticket.cutoff_ns:
                self._limited += 1
                ticket.limited = True
            elif self.predictive and ticket.deadline_ns and now + ticket.cost_ns > ticket.deadline_ns:
                self._infeasible += 1
            else:
                self._active.add(ticket)
            ticket.ready.set()

    @contextmanager
    def slot(self, timeout=60, *, cost_ns=0, budget_ms=None, tenant="default", cancel=None):
        ticket = self._acquire(timeout, cost_ns, budget_ms, tenant, cancel)
        if ticket.limited:
            raise WaitLimit
        if self.predictive and ticket.deadline_ns and ticket.admitted_ns + cost_ns > ticket.deadline_ns:
            raise Infeasible
        try:
            if cancel:
                cancel.check()
            yield ticket.admitted_ns - ticket.queued_ns
        finally:
            self._release(ticket)
