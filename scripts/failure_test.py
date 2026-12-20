"""Kill and replace a private Ollama process during concurrent real generations."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from urllib.request import urlopen

from infergrid.backends.ollama import MODEL
from infergrid.gateway.client import generate_via_gateway
from infergrid.gateway.discovery import available
from infergrid.gateway.server import temporary_gateway


def wait_for(condition, seconds=30):
    start = monotonic()
    while not condition():
        if monotonic() - start > seconds:
            raise RuntimeError("Timed out waiting for worker state")
        sleep(.05)
    return round((monotonic() - start) * 1000)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    with ExitStack() as scope:
        root = Path(scope.enter_context(TemporaryDirectory()))
        models = os.getenv("OLLAMA_MODELS") or str(Path.home()/".ollama/models")

        def start(port):
            home = root/str(port)
            home.mkdir(exist_ok=True)
            env = dict(os.environ, HOME=str(home), OLLAMA_MODELS=models,
                       OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_NO_CLOUD="1",
                       OLLAMA_NUM_PARALLEL="1", LLAMA_ARG_DEVICE="none", LLAMA_ARG_N_GPU_LAYERS="0")
            proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, start_new_session=True)
            scope.callback(stop, proc)
            wait_for(lambda: available(port, "ollama", MODEL))
            if proc.poll() is not None:
                raise RuntimeError("Isolated worker exited before testing")
            return proc

        a = free_port()
        victim = start(a)
        b = free_port()
        start(b)
        with temporary_gateway(2, 32, "fifo", 750, workers=[a, b], health_interval=.25,
                               worker_slots=1, cpu_threads=1) as port, ThreadPoolExecutor(12) as pool:
            def health():
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    return json.load(r)

            def job(i):
                return generate_via_gateway(port, f"Test {i}. List integers from 1 to 100.", 24).worker_port

            # Two serial warm-ups put the round-robin cursor back on A.
            if [job(-2), job(-1)] != [a, b]:
                raise RuntimeError("Unexpected initial membership")
            first = Event()
            active = pool.submit(generate_via_gateway, port, "List numbers from 1 to 1000.",
                                 1024, lambda _: first.set())
            if not first.wait(30):
                raise RuntimeError("No initial text")
            jobs = [pool.submit(job, i) for i in range(12)]
            wait_for(lambda: health()["waiting"] >= 3)
            victim.kill()
            victim.wait(timeout=5)
            removed = wait_for(lambda: health()["capacity"] == 1)
            try:
                active.result(timeout=10)
            except (RuntimeError, OSError) as error:
                print("Interrupted stream:", error)
            else:
                raise RuntimeError("Interrupted stream reported success")
            survivors = [task.result(timeout=90) for task in jobs]
            if set(survivors) != {b}:
                raise RuntimeError("Queued requests did not move to the survivor")
            start(a)
            restored = wait_for(lambda: health()["capacity"] == 2)
            if {job(13), job(14)} != {a, b}:
                raise RuntimeError("Replacement did not receive requests")
            wait_for(lambda: health()["active"] == health()["waiting"] == 0)
            print(json.dumps(dict(queued_completed=len(survivors), removal_poll_ms=removed,
                                  rediscovery_poll_ms=restored, recovered_workers=2, active=0, waiting=0)))


if __name__ == "__main__":
    main()
