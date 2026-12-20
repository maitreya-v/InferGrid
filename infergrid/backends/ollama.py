"""Watch a single local Ollama response and measure its two inference stages."""

from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection
import json
from time import perf_counter_ns

from .endpoints import Unavailable, address

MODEL = "qwen2.5:0.5b"
NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class Observation:
    prompt_tokens: int
    cached_tokens: int | None
    output_tokens: int
    load_ms: float | None
    prefill_ms: float | None
    decode_ms: float | None
    ttft_ms: float
    latency_ms: float
    stop_reason: str

    @property
    def tokens_per_second(self):
        return self.output_tokens * 1000 / self.decode_ms if self.decode_ms else None


def read_stream(lines, start, on_text=None, *, timings=True):
    """Use client timestamps for user-visible latency and server counters for compute."""
    first = None
    for line in lines:
        if not line.strip():
            continue
        event = json.loads(line)
        now = perf_counter_ns()
        if "error" in event:
            raise RuntimeError(event["error"])

        # One streamed piece can contain part of a token or several tokens.
        text = event.get("response", "")
        if text:
            if first is None:
                first = now
            if on_text:
                on_text(text)

        if event.get("done"):
            if first is None:
                raise RuntimeError("Ollama returned no answer text. Try a longer output limit.")
            try:
                return Observation(
                    prompt_tokens=event["prompt_eval_count"],
                    cached_tokens=event.get("prompt_eval_cached_count"),
                    output_tokens=event["eval_count"],
                    load_ms=event["load_duration"] / NS_PER_MS if timings else None,
                    prefill_ms=event["prompt_eval_duration"] / NS_PER_MS if timings else None,
                    decode_ms=event["eval_duration"] / NS_PER_MS if timings else None,
                    ttft_ms=(first - start) / NS_PER_MS,
                    latency_ms=(now - start) / NS_PER_MS,
                    stop_reason=event.get("done_reason", "unknown"),
                )
            except KeyError as error:
                raise RuntimeError(f"Missing Ollama metric: {error.args[0]}") from error
    raise RuntimeError("Ollama stopped streaming before it sent the final metrics.")


@contextmanager
def local_request(payload, *, gateway_port=None, worker_port=11434, budget_ms=None, cancel=None):
    body = json.dumps(payload)
    port = gateway_port or worker_port
    target = "Gateway" if gateway_port else "Ollama"
    client = HTTPConnection(*address(port), timeout=120)
    try:
        start = perf_counter_ns()
        headers = {"Content-Type": "application/json"}
        if gateway_port and budget_ms is not None:
            headers["X-InferGrid-Deadline-Ms"] = str(budget_ms)
        client.request("POST", "/api/generate", body, headers)
        if cancel:
            cancel.attach(client.sock)
        with client.getresponse() as response:
            if response.status != 200:
                detail = response.read(1024).decode(errors="replace")
                error = Unavailable if response.status in (502, 503, 504) else RuntimeError
                raise error(f"{target} HTTP {response.status}: {detail}")
            yield response, start
    except (ConnectionRefusedError, PermissionError) as error:
        if isinstance(port, str):
            raise Unavailable(f"Cannot reach {target} at {port}") from error
        if gateway_port:
            raise RuntimeError(f"Cannot reach InferGrid on port {port}. "
                               f"Start 'python3 -m infergrid serve --port {port}'.") from error
        raise Unavailable(
            f"Cannot reach local Ollama on port {port} ({error}). "
            f"Check the worker or start 'OLLAMA_HOST=127.0.0.1:{port} ollama serve'."
        ) from error
    finally:
        client.close()


def unload():
    """Only the explicit starts experiment evicts the local Qwen model."""
    with local_request({"model": MODEL, "keep_alive": 0, "stream": False}) as (response, _):
        event = json.load(response)
        if "error" in event or not event.get("done"):
            raise RuntimeError(event.get("error", "Ollama did not confirm unloading."))


def generation_payload(prompt, limit):
    if not isinstance(prompt, str) or not prompt.strip() or type(limit) is not int or not 1 <= limit <= 1024:
        raise ValueError("Use a nonempty prompt and a token limit from 1 to 1024.")
    return {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": limit, "num_ctx": 2048},
    }


def generate(prompt, limit, on_text=None):
    with local_request(generation_payload(prompt, limit)) as (response, start):
        return read_stream(response, start, on_text)
