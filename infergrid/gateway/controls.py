"""Process-local controls for trusted clients. No prompt or response data is retained."""

from contextlib import contextmanager, suppress
import re
from socket import SHUT_RDWR
from threading import Event, Lock
from time import monotonic


class Cancelled(Exception):
    pass


class Duplicate(Exception):
    pass


def identity(headers):
    tenants = headers.get_all("X-InferGrid-Tenant", ["default"])
    ids = headers.get_all("X-InferGrid-Request-Id", [])
    if len(tenants) != 1 or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", tenants[0]):
        raise ValueError("Expected one tenant name")
    if ids and (len(ids) != 1 or not re.fullmatch(r"[a-f0-9]{32}", ids[0])):
        raise ValueError("Expected one random 32-character lowercase hex request ID")
    return tenants[0], ids[0] if ids else None


class Cancellation:
    def __init__(self):
        self.event = Event()
        self.lock = Lock()
        self.upstream = None

    def check(self):
        if self.event.is_set():
            raise Cancelled

    def attach(self, sock):
        with self.lock:
            self.check()
            self.upstream = sock

    def stop(self):
        with self.lock:
            self.event.set()
            if self.upstream is not None:
                with suppress(OSError):
                    self.upstream.shutdown(SHUT_RDWR)


class Controls:
    def __init__(self, rps=0, capacity=4096):
        if not 0 <= rps <= 100000:
            raise ValueError("Use a tenant limit of 0 to 100000 requests per second")
        self.lock = Lock()
        self.live = {}
        self.buckets = {}
        self.rps = rps
        self.capacity = capacity

    def allow(self, tenant):
        if not self.rps:
            return True
        with self.lock:
            now = monotonic()
            if tenant not in self.buckets and len(self.buckets) >= self.capacity:
                # After a second of inactivity a bucket is full regardless of its history.
                self.buckets = {k: v for k, v in self.buckets.items() if now - v[0] < 1}
                if len(self.buckets) >= self.capacity:
                    return False
            last, tokens = self.buckets.get(tenant, (now, self.rps))
            tokens = min(self.rps, tokens + self.rps * (now - last))
            allowed = tokens >= 1
            self.buckets[tenant] = now, tokens - int(allowed)
            return allowed

    @contextmanager
    def register(self, key):
        if key[1] is None:
            yield None
            return
        token = Cancellation()
        with self.lock:
            if key in self.live:
                raise Duplicate
            self.live[key] = token
        try:
            yield token
        finally:
            with self.lock:
                del self.live[key]

    def cancel(self, key):
        with self.lock:
            token = self.live.get(key)
            if not token or token.event.is_set():
                return False
            token.stop()
            return True
