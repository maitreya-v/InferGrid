"""Poll model availability on configured workers or a headless Service."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import json
import socket
from threading import Event, Lock, Thread

from ..backends.endpoints import address, endpoint


def resolve(service):
    host, port = address(service)
    records = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    return tuple(sorted({endpoint(f"{r[4][0]}:{port}") for r in records}, key=str))


def available(worker, engine, model):
    client = HTTPConnection(*address(worker), timeout=2)
    try:
        client.request("GET", "/v1/models" if engine == "vllm" else "/api/tags")
        with client.getresponse() as response:
            if response.status != 200:
                return False
            data = json.loads(response.read(2**20))
            collection, key = ("data", "id") if engine == "vllm" else ("models", "name")
            return any(item.get(key) == model for item in data[collection])
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return False
    finally:
        client.close()


class Monitor:
    def __init__(self, router, engine, model, interval, service=None, dependency=None):
        self.router, self.engine, self.model = router, engine, model
        self.interval, self.service = interval, service
        self.static = router.ports
        self.dependency = dependency
        self.probe_lock = Lock()
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True, name="worker-health")

    def refresh(self):
        # Prevent an earlier background probe from undoing a failure-triggered refresh.
        with self.probe_lock:
            self._probe()

    def _probe(self):
        try:
            candidates = resolve(self.service) if self.service else self.static
        except OSError:
            # A transient lookup failure needn't take responding workers offline.
            candidates = self.router.ports
        if self.dependency and not available(self.dependency, self.engine, self.model):
            candidates = ()
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = pool.map(lambda w: available(w, self.engine, self.model), candidates)
            self.router.reconcile([w for w, ok in zip(candidates, results) if ok])

    def run(self):
        while not self.stop.wait(self.interval):
            self.refresh()

    def start(self):
        self.refresh()
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)
