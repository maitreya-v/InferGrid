"""Watch a single local Ollama response and measure its two inference stages."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
from time import perf_counter_ns


MODEL = "qwen2.5:0.5b"
PROMPT = "Repeat this sentence exactly: Inference generates one token at a time."
NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class Observation:
    prompt_tokens: int
    cached_tokens: int | None
    output_tokens: int
    load_ms: float
    prefill_ms: float
    decode_ms: float
    ttft_ms: float
    latency_ms: float
    stop_reason: str

    @property
    def tokens_per_second(self):
        return self.output_tokens * 1000 / self.decode_ms if self.decode_ms else None


def read_stream(lines, start, on_text=None):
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
                    load_ms=event["load_duration"] / NS_PER_MS,
                    prefill_ms=event["prompt_eval_duration"] / NS_PER_MS,
                    decode_ms=event["eval_duration"] / NS_PER_MS,
                    ttft_ms=(first - start) / NS_PER_MS,
                    latency_ms=(now - start) / NS_PER_MS,
                    stop_reason=event.get("done_reason", "unknown"),
                )
            except KeyError as error:
                raise RuntimeError(f"Missing Ollama metric: {error.args[0]}") from error
    raise RuntimeError("Ollama stopped streaming before it sent the final metrics.")


@contextmanager
def local_request(payload):
    body = json.dumps(payload)
    client = HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        start = perf_counter_ns()
        client.request("POST", "/api/generate", body, {"Content-Type": "application/json"})
        with client.getresponse() as response:
            if response.status != 200:
                detail = response.read(1024).decode(errors="replace")
                raise RuntimeError(f"Ollama HTTP {response.status}: {detail}")
            yield response, start
    except (ConnectionRefusedError, PermissionError) as error:
        raise RuntimeError(
            f"Cannot reach local Ollama on port 11434 ({error}). "
            "Check 'ollama list' in Terminal. If Ollama is stopped, start 'ollama serve'."
        ) from error
    finally:
        client.close()


def unload():
    """Only the explicit starts experiment evicts the local Qwen model."""
    with local_request({"model": MODEL, "keep_alive": 0, "stream": False}) as (response, _):
        event = json.load(response)
        if "error" in event or not event.get("done"):
            raise RuntimeError(event.get("error", "Ollama did not confirm unloading."))


def generate(prompt, limit, on_text=None):
    if not prompt.strip() or not 1 <= limit <= 1024:
        raise ValueError("Use a nonempty prompt and a token limit from 1 to 1024.")
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": limit, "num_ctx": 2048},
    }
    with local_request(payload) as (response, start):
        return read_stream(response, start, on_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=48, help="maximum output tokens")
    args = parser.parse_args()

    print(f"Prompt  {args.prompt}\n{MODEL}  ", end="", flush=True)
    try:
        result = generate(args.prompt, args.tokens, lambda text: print(text, end="", flush=True))
    except (OSError, HTTPException, RuntimeError, ValueError) as error:
        raise SystemExit(f"\n{error}") from error

    cache = "unknown" if result.cached_tokens is None else result.cached_tokens
    print(f"\n\nInput     {result.prompt_tokens} tokens ({cache} cached)")
    print(f"Output    {result.output_tokens} tokens (finish: {result.stop_reason})")
    print(f"\nServer    Load {result.load_ms:.1f} ms  |  Prefill {result.prefill_ms:.1f} ms"
          f"  |  Decode {result.decode_ms:.1f} ms")
    print(f"Client    First text {result.ttft_ms:.1f} ms  |  Finished {result.latency_ms:.1f} ms")
    if result.tokens_per_second is not None:
        print(f"Speed     {result.tokens_per_second:.1f} output tokens/s during generation")


if __name__ == "__main__":
    main()
