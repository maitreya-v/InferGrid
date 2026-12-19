"""Streaming inference gateway."""

from contextlib import contextmanager
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

from ..backends import vllm
from ..backends.ollama import MODEL, generation_payload, local_request
from . import DEFAULT_AGING_MS, DEFAULT_WORKERS
from .chat import ChatStream, parse_chat
from .routing import Router
from .scheduler import Infeasible, QueueFull, Scheduler, estimate_cost_ns

MAX_BODY = 64 * 1024


def parse_payload(body):
    data = json.loads(body)
    if not isinstance(data, dict) or data.keys() - {"model", "prompt", "stream", "options", "keep_alive"}:
        raise ValueError("Expected an InferGrid generation request")
    if data.get("model", MODEL) != MODEL or data.get("stream", True) is not True:
        raise ValueError(f"Only streaming {MODEL} is supported")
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
        if self.path == "/health":
            self.reply(200, {**self.server.scheduler.snapshot(), **self.server.router.snapshot()})
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path not in ("/api/generate", "/v1/chat/completions"):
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
            budgets = self.headers.get_all("X-InferGrid-Deadline-Ms", [])
            budget = int(budgets[0]) if budgets else None
            if budgets and (len(budgets) != 1 or not 1 <= budget <= 600_000):
                raise ValueError("Provide a single completion budget between 1 and 600000 ms")
            self.chat = None
            if self.path == "/v1/chat/completions":
                model = getattr(self.server, "model", MODEL)
                payload, usage = parse_chat(body, model)
                self.chat = ChatStream(model, usage)
            else:
                payload = parse_payload(body)
        except (ValueError, RecursionError) as exc:
            return self.reply(400, {"error": str(exc)})

        scheduler = self.server.scheduler
        cost_ns = estimate_cost_ns(payload["prompt"], payload["options"]["num_predict"])
        try:
            with scheduler.slot(cost_ns=cost_ns, budget_ms=budget) as wait_ns:
                with self.server.router.reserve(cost_ns, prompt=payload["prompt"],
                                                output_limit=payload["options"]["num_predict"]) as assignment:
                    self.forward(payload, wait_ns, cost_ns, assignment)
        except Infeasible:
            self.reply(429, {"error": "Predicted deadline miss"})
        except QueueFull:
            self.reply(429, {"error": "Gateway queue full"})
        except TimeoutError:
            self.reply(503, {"error": "Gateway queue wait expired"})
        except (BrokenPipeError, ConnectionResetError):
            return

    def forward(self, payload, wait_ns, cost_ns, assignment):
        started = False
        try:
            engine = getattr(self.server, "engine", "ollama")
            model = getattr(self.server, "model", MODEL)
            source = (vllm.request(payload, assignment.port, model) if engine == "vllm"
                      else local_request(payload, worker_port=assignment.port))
            with source as (upstream, _):
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if self.chat else "application/x-ndjson")
                self.send_header("X-InferGrid-Engine", engine)
                self.send_header("X-InferGrid-Model", model)
                self.send_header("X-InferGrid-Queue-Ns", str(wait_ns))
                router = self.server.router
                self.send_header("X-InferGrid-Routing", router.policy)
                self.send_header("X-InferGrid-Workers", ",".join(map(str, router.ports)))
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
                for line in upstream:
                    if assignment.stream is not None:
                        router.observe(assignment, line)
                    # BaseHTTPRequestHandler's default writer sends immediately.
                    if self.chat:
                        event = json.loads(line)
                        if not isinstance(event, dict) or "error" in event:
                            raise RuntimeError("Invalid chat stream")
                        self.wfile.write(self.chat.encode(event))
                    else:
                        self.wfile.write(line)
        except (OSError, HTTPException, RuntimeError, ValueError, KeyError) as exc:
            if not started:
                self.reply(502, {"error": f"{engine} worker {assignment.port} unavailable: {exc}"})
            # Once headers are sent, close the stream. The client requires a final
            # done event and will record a truncated stream as a failed request.


class Gateway(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port, concurrency, queue_size, policy="fifo", aging_ms=DEFAULT_AGING_MS,
                 *, workers=DEFAULT_WORKERS, routing="round-robin", bind="127.0.0.1", engine="ollama", model=MODEL, predictive=False):
        self.engine, self.model = engine, vllm.model_name(model)
        self.router = Router(workers, routing)
        if port in self.router.ports:
            raise ValueError("The gateway and its workers need different ports")
        self.scheduler = Scheduler(concurrency, queue_size, policy, aging_ms, predictive=predictive)
        super().__init__((bind, port), Handler)
        if self.server_port in self.router.ports:
            self.server_close()
            raise ValueError("Temporary gateway port overlaps an offline worker. Start all workers first.")


@contextmanager
def temporary_gateway(concurrency, queue_size, policy, aging_ms, **routing_options):
    """Use a free loopback port for one comparison sweep. Leave existing servers alone."""
    with Gateway(0, concurrency, queue_size, policy, aging_ms, **routing_options) as gateway:
        thread = Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield gateway.server_port
        finally:
            gateway.shutdown()
            thread.join()


def serve(port, concurrency, queue_size, policy="fifo", aging_ms=DEFAULT_AGING_MS,
          *, workers=DEFAULT_WORKERS, routing="round-robin", bind="127.0.0.1", engine="ollama", model=MODEL, predictive=False):
    with Gateway(port, concurrency, queue_size, policy, aging_ms, workers=workers, routing=routing,
                 bind=bind, engine=engine, model=model, predictive=predictive) as gateway:
        print(f"{policy.upper()} gateway at http://{bind}:{port} | {concurrency} active | "
              f"{queue_size} waiting | {engine} {model} | {routing} on {list(workers)}", flush=True)
        try:
            gateway.serve_forever()
        except KeyboardInterrupt:
            print("Gateway stopped.")
