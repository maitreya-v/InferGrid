"""Streaming inference gateway."""

from contextlib import contextmanager
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from time import perf_counter_ns

from ..backends import vllm
from ..backends.endpoints import Unavailable
from ..backends.ollama import MODEL, generation_payload, local_request
from . import DEFAULT_AGING_MS, DEFAULT_WORKERS
from .chat import ChatStream, parse_chat
from .controls import Cancelled, Controls, Duplicate, identity
from .pools import Pools
from .routing import NoWorker
from .telemetry import Telemetry
from .scheduler import Infeasible, QueueFull, Scheduler, WaitLimit, estimate_cost_ns

MAX_BODY = 64 * 1024
WEB = Path(__file__).resolve().parents[1] / "web"
ASSETS = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}


def parse_payload(body, model=MODEL):
    data = body if isinstance(body, dict) else json.loads(body)
    if not isinstance(data, dict) or data.keys() - {"model", "prompt", "stream", "options", "keep_alive"}:
        raise ValueError("Expected an InferGrid generation request")
    if data.get("model", model) != model or data.get("stream", True) is not True:
        raise ValueError(f"Only streaming {model} is supported")
    options = data.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("Expected an options object")
    payload = generation_payload(data.get("prompt"), options.get("num_predict", 48))
    if data.get("keep_alive", "5m") != "5m" or any(
            k not in payload["options"] or payload["options"][k] != v for k, v in options.items()):
        raise ValueError("Only num_predict is configurable")
    return payload


class Handler(BaseHTTPRequestHandler):
    # One HTTP/1.0 response per connection. Closing delimits the streamed body.
    timeout = 15

    def log_request(self, *args):
        pass  # Keep request logging out of the benchmark path.

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if status in (429, 503):
            self.send_header("Retry-After", "1")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        pools = getattr(self.server, "pools", self.server.router)
        path = self.path.partition("?")[0]
        if path in ASSETS:
            filename, kind = ASSETS[path]
            body = (WEB / filename).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                             "base-uri 'none'; object-src 'none'; form-action 'self'")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/metrics":
            body = self.server.telemetry.render(self.server.scheduler, pools)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/ready":
            count = len(pools.ports)
            self.reply(200 if count else 503, {"ready_workers": count})
        elif self.path == "/health":
            self.reply(200, {**self.server.scheduler.snapshot(), **pools.snapshot(),
                             "cpu_threads": getattr(self.server, "cpu_threads", None),
                             "worker_slots": self.server.router.worker_slots,
                             "prefill_worker": getattr(self.server, "prefill_worker", None),
                             "engine": getattr(self.server, "engine", "ollama"),
                             "model": getattr(self.server, "model", MODEL)})
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path not in ("/api/generate", "/v1/chat/completions", "/api/cancel"):
            return self.reply(404, {"error": "Unknown endpoint"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Expected application/json"})
        if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.reply(400, {"error": "Expected a single Content-Length"})
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"error": "Body must be between 1 and 65536 bytes"})
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("Incomplete body")
            tenant, rid = identity(self.headers)
            controls = getattr(self.server, "controls", None)
            if self.path == "/api/cancel":
                if not rid or json.loads(body) != {}:
                    raise ValueError("Send an empty object and a request ID")
                stopped = controls and controls.cancel((tenant, rid))
                if stopped:
                    self.server.telemetry.increment("cancelled")
                return self.reply(200 if stopped else 404, {"cancelled": bool(stopped)})
            default = getattr(self.server, "model", MODEL)
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
            model = data.get("model", default)
            pools = getattr(self.server, "pools", None)
            if not isinstance(model, str) or model not in (pools.routers if pools else [default]):
                raise ValueError("Unknown model")
            self.router = pools.routers[model] if pools else self.server.router
            budgets = self.headers.get_all("X-InferGrid-Deadline-Ms", [])
            budget = int(budgets[0]) if budgets else None
            if budgets and (len(budgets) != 1 or not 1 <= budget <= 600_000):
                raise ValueError("Provide a single completion budget between 1 and 600000 ms")
            self.chat = None
            if self.path == "/v1/chat/completions":
                payload, usage = parse_chat(data, model)
                self.chat = ChatStream(model, usage)
            else:
                payload = parse_payload(data, model)
            payload["model"] = model
            payload["prompt"].encode("utf-8")  # reject unpaired surrogates before prefix processing
        except (ValueError, RecursionError) as exc:
            return self.reply(400, {"error": str(exc)})

        self.begin = perf_counter_ns()
        self.budget = budget
        self.metrics = getattr(self.server, "telemetry", None)
        if controls and not controls.allow(tenant):
            self.metrics.increment("rate_limited")
            return self.reply(429, {"error": "Tenant rate limit exceeded"})
        if self.metrics and budget:
            self.metrics.increment("budgeted")
        scheduler = self.server.scheduler
        cost_ns = estimate_cost_ns(payload["prompt"], payload["options"]["num_predict"])
        try:
            if not self.router.ports:
                raise NoWorker
            with (controls or Controls()).register((tenant, rid)) as self.cancel:
                with scheduler.slot(cost_ns=cost_ns, budget_ms=budget, tenant=tenant,
                                    cancel=self.cancel) as wait_ns:
                    self.dispatch(payload, wait_ns, cost_ns)
        except Duplicate:
            self.reply(409, {"error": "Duplicate live request ID"})
        except Cancelled:
            self.reply(409, {"error": "Request cancelled"})
        except NoWorker:
            if self.metrics:
                self.metrics.increment("errors")
            self.reply(503, {"error": "No ready inference worker"})
        except Infeasible:
            self.reply(429, {"error": "Predicted deadline miss"})
        except WaitLimit:
            self.reply(429, {"error": "Queue wait budget exhausted"})
        except QueueFull:
            self.reply(429, {"error": "Gateway queue full"})
        except TimeoutError:
            self.reply(503, {"error": "Gateway queue wait expired"})
        except (BrokenPipeError, ConnectionResetError):
            return

    def dispatch(self, payload, wait_ns, cost_ns):
        router = self.router
        engine = getattr(self.server, "engine", "ollama")
        model = payload["model"]
        excluded = set()
        for attempt in range(2):
            with router.reserve(cost_ns, prompt=payload["prompt"], exclude=excluded,
                                output_limit=payload["options"]["num_predict"]) as assignment:
                started = False
                if attempt and self.metrics:
                    self.metrics.increment("retries")
                try:
                    if engine == "vllm":
                        source = vllm.request(payload, assignment.port, model, cancel=self.cancel,
                                              prefill_worker=getattr(self.server, "prefill_worker", None))
                    else:
                        threads = getattr(self.server, "cpu_threads", None)
                        if threads:
                            # Operator setting only. Never take runner options from a client.
                            count = threads.get(assignment.port) if isinstance(threads, dict) else threads
                            if count:
                                payload["options"]["num_thread"] = count
                            else:
                                payload["options"].pop("num_thread", None)
                        source = local_request(payload, worker_port=assignment.port, cancel=self.cancel)
                    with source as (upstream, _):
                        if self.cancel:
                            self.cancel.check()
                        started = True
                        self.stream_headers(assignment, engine, model, wait_ns, cost_ns)
                        self.forward(upstream, assignment, wait_ns)
                    return
                except (OSError, HTTPException, RuntimeError, ValueError, KeyError, RecursionError) as exc:
                    if self.cancel and self.cancel.event.is_set():
                        if started:
                            return
                        raise Cancelled from exc
                    transient = isinstance(exc, (Unavailable, ConnectionRefusedError, ConnectionResetError,
                                                  HTTPException, TimeoutError))
                    # Refresh before releasing this scheduler slot. An interrupted
                    # stream must never be replayed, even if another worker is free.
                    if transient or isinstance(exc, RuntimeError):
                        for monitor in getattr(getattr(self.server, "pools", None), "monitors", ()):
                            if monitor.router is router:
                                monitor.refresh()
                    if not started and transient and not attempt and any(
                            p != assignment.port for p in router.ports):
                        excluded.add(assignment.port)
                        continue
                    if self.metrics:
                        self.metrics.increment("errors")
                    if not started:
                        self.reply(502, {"error": f"{engine} worker {assignment.port} unavailable"})
                    # Closing an incomplete response signals failure. Never replay streamed text.
                    return

    def stream_headers(self, assignment, engine, model, wait_ns, cost_ns):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if self.chat else "application/x-ndjson")
        self.send_header("X-InferGrid-Engine", engine)
        self.send_header("X-InferGrid-Model", model)
        self.send_header("X-InferGrid-Queue-Ns", str(wait_ns))
        router = self.router
        self.send_header("X-InferGrid-Routing", router.policy)
        self.send_header("X-InferGrid-Workers", ",".join(map(str, assignment.members)))
        self.send_header("X-InferGrid-Worker", str(assignment.port))
        self.send_header("X-InferGrid-Prefix-Tokens", str(assignment.prefix_tokens))
        self.send_header("X-InferGrid-Active-Before", str(assignment.active_before))
        self.send_header("X-InferGrid-Work-Before-Ns", str(assignment.work_ns_before))
        self.send_header("X-InferGrid-Static-Before-Ns", str(assignment.static_ns_before))
        scheduler = self.server.scheduler
        self.send_header("X-InferGrid-Concurrency", str(scheduler.concurrency))
        self.send_header("X-InferGrid-Predictive", str(int(scheduler.predictive)))
        self.send_header("X-InferGrid-Queue-Size", str(scheduler.queue_size))
        self.send_header("X-InferGrid-Policy", scheduler.policy)
        self.send_header("X-InferGrid-Cost-Ns", str(cost_ns))
        if scheduler.aging_ms is not None:
            self.send_header("X-InferGrid-Aging-Ms", str(scheduler.aging_ms))
        self.end_headers()

    def forward(self, upstream, assignment, wait_ns):
        first = None
        for line in upstream:
            if self.cancel and self.cancel.event.is_set():
                return
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict) or "error" in event:
                raise RuntimeError("Invalid generation stream")
            if event.get("response") and first is None:
                first = perf_counter_ns()
            done = event.get("done") is True
            if done and (first is None or type(event.get("eval_count")) is not int
                         or event["eval_count"] < 1 or type(event.get("prompt_eval_count")) is not int):
                raise RuntimeError("Incomplete worker response")
            if assignment.stream is not None:
                self.router.observe(assignment, event)
            self.wfile.write(self.chat.encode(event) if self.chat else line)
            if done:
                if self.metrics:
                    self.metrics.complete(event=event, latency=(perf_counter_ns() - self.begin) / 1e9,
                                          first=(first - self.begin) / 1e9, wait=wait_ns / 1e9,
                                          budget=self.budget, predicted=assignment.prefix_tokens)
                return
        raise RuntimeError("Worker stream ended prematurely")


class Gateway(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port, concurrency, queue_size, policy="fifo", aging_ms=DEFAULT_AGING_MS,
                 *, workers=DEFAULT_WORKERS, routing="round-robin", bind="127.0.0.1", engine="ollama",
                 model=MODEL, predictive=False, discover=None, health_interval=0, tenant_rps=0,
                 pools=(), prefill_worker=None, worker_slots=None, max_queue_ms=None, cpu_threads=None):
        self.engine, self.model = engine, vllm.model_name(model)
        self.pools = Pools(engine, model, workers, routing, pools, health_interval, discover)
        self.prefill_worker = prefill_worker
        if prefill_worker:
            if engine != "vllm" or pools or prefill_worker in (*self.pools.ports, port):
                raise ValueError("Disaggregated serving needs one vLLM model and a separate producer")
            for monitor in self.pools.monitors:
                monitor.dependency = prefill_worker
        self.router = self.pools.routers[model]
        self.telemetry = Telemetry()
        self.controls = Controls(tenant_rps)
        if port in self.pools.ports:
            raise ValueError("The gateway and its workers need different ports")
        self.scheduler = Scheduler(concurrency, queue_size, policy, aging_ms, predictive=predictive,
                                   max_queue_ms=max_queue_ms)
        if worker_slots is not None:
            if worker_slots < 1 or pools:
                raise ValueError("Worker slots require a positive limit and a single pool")
            self.router.worker_slots = worker_slots
            self.router.on_resize = self.scheduler.resize
            self.scheduler.resize(len(self.router.ports) * worker_slots)
        if cpu_threads is not None:
            counts = cpu_threads.values() if isinstance(cpu_threads, dict) else [cpu_threads]
            if engine != "ollama" or not all(1 <= n <= 256 for n in counts):
                raise ValueError("Use 1 to 256 CPU threads with Ollama")
            if isinstance(cpu_threads, dict) and (discover or set(cpu_threads) != set(self.pools.ports)):
                raise ValueError("Specify thread counts for all static workers or one shared value")
        self.cpu_threads = cpu_threads
        super().__init__((bind, port), Handler)
        if self.server_port in self.pools.ports:
            self.server_close()
            raise ValueError("Temporary gateway port overlaps an offline worker. Start all workers first.")


@contextmanager
def temporary_gateway(concurrency, queue_size, policy, aging_ms, **routing_options):
    """Use a free loopback port for one comparison sweep. Leave existing servers alone."""
    with Gateway(0, concurrency, queue_size, policy, aging_ms, **routing_options) as gateway:
        for monitor in gateway.pools.monitors:
            monitor.start()
        thread = Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield gateway.server_port
        finally:
            gateway.shutdown()
            thread.join()
            for monitor in gateway.pools.monitors:
                monitor.close()


def serve(port, concurrency, queue_size, policy="fifo", aging_ms=DEFAULT_AGING_MS,
          *, workers=DEFAULT_WORKERS, routing="round-robin", bind="127.0.0.1", engine="ollama",
          model=MODEL, predictive=False, discover=None, health_interval=0, tenant_rps=0, pools=(),
          prefill_worker=None, worker_slots=None, max_queue_ms=None, cpu_threads=None):
    with Gateway(port, concurrency, queue_size, policy, aging_ms, workers=workers, routing=routing,
                 bind=bind, engine=engine, model=model, predictive=predictive,
                 discover=discover, health_interval=health_interval, tenant_rps=tenant_rps, pools=pools,
                 prefill_worker=prefill_worker, worker_slots=worker_slots, max_queue_ms=max_queue_ms,
                 cpu_threads=cpu_threads) as gateway:
        print(f"{policy.upper()} gateway at http://{bind}:{port} | {concurrency} active | "
              f"{queue_size} waiting | {engine} {model} | {routing} on {list(workers)}", flush=True)
        try:
            for monitor in gateway.pools.monitors:
                monitor.start()
            gateway.serve_forever()
        except KeyboardInterrupt:
            print("Gateway stopped.")
        finally:
            for monitor in gateway.pools.monitors:
                monitor.close()
