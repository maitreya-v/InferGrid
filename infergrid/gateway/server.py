"""Loopback-only, streaming subset of Ollama's generate API."""

from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

from ..backends.ollama import MODEL, generation_payload, local_request
from .scheduler import QueueFull, Scheduler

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
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, self.server.scheduler.snapshot())
        else:
            self.reply(404, {"error": "Unknown endpoint"})

    def do_POST(self):
        if self.path != "/api/generate":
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
            payload = parse_payload(body)
        except (ValueError, RecursionError) as exc:
            return self.reply(400, {"error": str(exc)})

        scheduler = self.server.scheduler
        try:
            with scheduler.slot() as wait_ns:
                self.forward(payload, wait_ns)
        except QueueFull:
            self.reply(429, {"error": "Gateway queue full"})
        except TimeoutError:
            self.reply(503, {"error": "Gateway queue wait expired"})
        except (BrokenPipeError, ConnectionResetError):
            return

    def forward(self, payload, wait_ns):
        started = False
        try:
            with local_request(payload) as (upstream, _):
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("X-InferGrid-Queue-Ns", str(wait_ns))
                self.send_header("X-InferGrid-Concurrency", str(self.server.scheduler.concurrency))
                self.send_header("X-InferGrid-Queue-Size", str(self.server.scheduler.queue_size))
                self.end_headers()
                for line in upstream:
                    # BaseHTTPRequestHandler's default writer sends immediately.
                    self.wfile.write(line)
        except (OSError, HTTPException, RuntimeError) as exc:
            if not started:
                self.reply(502, {"error": f"Ollama unavailable: {exc}"})
            # Once headers are sent, close the stream. The client requires a final
            # done event and will record a truncated stream as a failed request.


class Gateway(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port, concurrency, queue_size):
        self.scheduler = Scheduler(concurrency, queue_size)
        super().__init__(("127.0.0.1", port), Handler)


def serve(port, concurrency, queue_size):
    with Gateway(port, concurrency, queue_size) as gateway:
        print(f"FIFO gateway at http://127.0.0.1:{port} | {concurrency} active | "
              f"{queue_size} waiting | {MODEL}", flush=True)
        try:
            gateway.serve_forever()
        except KeyboardInterrupt:
            print("Gateway stopped.")
