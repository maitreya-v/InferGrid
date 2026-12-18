"""Optional local CPU reference with an explicit pool of inference slots."""

from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from threading import Lock
from time import perf_counter_ns

from .llama_cpp import backend, context, load_model
from ..metrics import Measurement


class SlotPool:
    """Hand each released context directly to the oldest waiting client."""

    def __init__(self, runners):
        self.available = deque(runners)
        self.waiting = deque()
        self.lock = Lock()

    def reserve(self):
        ticket = Future()
        with self.lock:
            if self.available:
                ticket.set_result(self.available.popleft())
            else:
                self.waiting.append(ticket)
        return ticket

    def release(self, run):
        with self.lock:
            if not self.waiting:
                self.available.append(run)
                return
            ticket = self.waiting.popleft()
        # Reserve the slot for this client before a newly arrived one can take it.
        ticket.set_result(run)

    def __call__(self, job):
        arrived = perf_counter_ns()
        run = self.reserve().result()
        try:
            wait_ms = (perf_counter_ns() - arrived) / 1e6
            result = run(job.prompt, job.limit)
        finally:
            self.release(run)
        first = result["start"] + round(result["first_ms"] * 1e6)
        reason = "length" if result["output_tokens"] == job.limit else "stop"
        return Measurement(first, result["prompt_tokens"], 0, result["output_tokens"],
                           result["prefill_ms"], reason, wait_ms)


@contextmanager
def cpu_pool(slots):
    with backend() as lib, load_model(lib) as (model, _), ExitStack() as stack:
        runners = []
        for _ in range(slots):
            run, _ = stack.enter_context(context(lib, model))
            run("Say hello.", 4)
            runners.append(run)
        yield SlotPool(runners)
