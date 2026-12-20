"""Select and reserve inference workers for admitted requests."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from threading import Lock
from time import perf_counter_ns

from ..backends.endpoints import endpoint
from . import DEFAULT_WORKERS, ROUTING_POLICIES
from .prefix import PrefillHistory, PrefixIndex, blocks
from .scheduler import DEFAULT_DECODE_NS, PREFILL_NS
from .progress import DecodeHistory, StreamProgress


@dataclass
class _Worker:
    port: int | str
    active: int = 0
    work_ns: int = 0
    assigned: int = 0
    prefill: PrefillHistory = field(default_factory=PrefillHistory)
    prefixes: PrefixIndex = field(default_factory=PrefixIndex)
    history: DecodeHistory = field(default_factory=DecodeHistory)
    streams: set[StreamProgress] = field(default_factory=set)

    def load_ns(self):
        if self.streams:
            return sum(stream.remaining_ns(self.history) for stream in self.streams)
        return self.work_ns


@dataclass(frozen=True)
class Assignment:
    port: int | str
    active_before: int
    work_ns_before: int
    static_ns_before: int
    stream: StreamProgress | None = None
    prefix_tokens: int = 0
    keys: tuple[bytes, ...] = ()
    members: tuple[int | str, ...] = ()


class NoWorker(Exception):
    """No eligible backend can take this request."""


class Router:
    """Keep the selection and accounting atomic without locking during inference."""

    def __init__(self, ports=DEFAULT_WORKERS, policy="round-robin"):
        self.ports = tuple(map(endpoint, ports))
        if not self.ports:
            raise ValueError("Provide local worker ports from 1 through 65535")
        if len(self.ports) != len(set(self.ports)):
            raise ValueError("Each worker needs a distinct address")
        if policy not in ROUTING_POLICIES:
            raise ValueError("Unknown routing policy")
        self.policy = policy
        self._workers = {port: _Worker(port) for port in self.ports}
        self.worker_slots = None
        self.on_resize = None
        self._cursor = 0
        self._lock = Lock()

    def reconcile(self, ports):
        """Remove drained identities. In-flight reservations retain the original worker object."""
        with self._lock:
            self.ports = tuple(ports)
            self._workers = {p: self._workers.get(p) or _Worker(p) for p in self.ports}
            self._cursor %= max(1, len(self.ports))
            if self.on_resize:
                self.on_resize(len(self.ports) * self.worker_slots)

    def snapshot(self):
        with self._lock:
            workers = []
            for w in self._workers.values():
                state = dict(port=w.port, active=w.active, outstanding_ms=w.load_ns() / 1e6,
                             assigned=w.assigned)
                if self.policy in ("adaptive", "prefix", "calibrated"):
                    state.update(static_ms=w.work_ns / 1e6,
                                 remaining_tokens=sum(s.remaining_tokens() for s in w.streams),
                                 decode_ms_per_token=w.history.ns_per_token / 1e6,
                                 tokens_per_chunk=w.history.tokens_per_chunk,
                                 samples=w.history.samples)
                if self.policy == "calibrated":
                    state.update(prefill_ms_per_token=w.prefill.ns_per_token / 1e6,
                                 prefill_samples=w.prefill.samples, prefix_confidence=w.prefill.confidence)
                workers.append(state)
            return dict(routing=self.policy, workers=workers)

    def _select(self, keys, exclude, tokens, limit):
        size = len(self.ports)
        order = [(self._cursor + i) % size for i in range(size)]
        order = [i for i in order if self.ports[i] not in exclude]
        if self.worker_slots:
            order = [i for i in order if self._workers[self.ports[i]].active < self.worker_slots]
        if not order:
            raise NoWorker
        index = order[0]
        if self.policy != "round-robin":

            def score(i):
                worker = self._workers[self.ports[i]]
                if self.policy == "least-connections":
                    return worker.active
                if self.policy == "calibrated":
                    prefill = worker.prefill.estimate(tokens, worker.prefixes.tokens(keys))
                    return worker.load_ns() + prefill + limit * worker.history.ns_per_token
                # Incoming decode and full prefill estimates are common to all
                # candidates. Subtract only the estimated redundant prefill.
                return worker.load_ns() - worker.prefixes.tokens(keys) * PREFILL_NS

            index = min(order, key=score)
        self._cursor = (index + 1) % size
        return self._workers[self.ports[index]]

    def observe(self, assignment, line):
        """Monitor a copy of the NDJSON event without changing the forwarded bytes."""
        stream = assignment.stream
        if stream is None:
            return
        now = perf_counter_ns()
        try:
            event = line if isinstance(line, dict) else json.loads(line)
        except (ValueError, RecursionError):
            return
        if not isinstance(event, dict):
            return
        with self._lock:
            worker = self._workers.get(assignment.port)
            if worker and stream in worker.streams:
                if (not stream.done and event.get("done") is True
                        and "error" not in event and type(event.get("eval_count")) is int
                        and event["eval_count"] > 0):
                    if self.policy == "calibrated":
                        worker.prefill.learn(event, assignment.prefix_tokens)
                    if assignment.keys:
                        worker.prefixes.remember(assignment.keys)
                stream.observe(event, now, worker.history)

    @contextmanager
    def reserve(self, cost_ns, *, output_limit=None, prompt="", exclude=()):
        if cost_ns < 0:
            raise ValueError("Estimated cost must be nonnegative")
        stream = None
        if self.policy in ("adaptive", "prefix", "calibrated"):
            if type(output_limit) is not int or not 1 <= output_limit <= 1024:
                raise ValueError("Adaptive routing needs a valid output limit")
            stream = StreamProgress(cost_ns, output_limit)
        tokens = (len(prompt) + 3) // 4
        keys = blocks(prompt) if self.policy in ("prefix", "calibrated") else ()
        with self._lock:
            worker = self._select(keys, exclude, tokens, output_limit)
            reused = worker.prefixes.tokens(keys)
            if self.policy == "calibrated":
                # StreamProgress replaces the baseline decode term with the live rate.
                stream.cost_ns = worker.prefill.estimate(tokens, reused) + output_limit * DEFAULT_DECODE_NS
            elif reused:
                stream.cost_ns = max(0, cost_ns - reused * PREFILL_NS)
            assignment = Assignment(worker.port, worker.active, worker.load_ns(), worker.work_ns,
                                    stream, reused, keys, self.ports)
            worker.active += 1
            worker.work_ns += cost_ns
            worker.assigned += 1
            if stream is not None:
                worker.streams.add(stream)
        try:
            yield assignment
        finally:
            with self._lock:
                if stream is not None:
                    worker.streams.remove(stream)
                worker.active -= 1
                worker.work_ns -= cost_ns
