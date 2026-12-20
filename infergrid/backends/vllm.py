"""OpenAI chat streaming adapter. Preserve usage, never infer tokens from chunks."""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
import re
from time import perf_counter_ns
from uuid import uuid4

from .endpoints import Unavailable, address
from .ollama import generation_payload, read_stream

MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def model_name(value):
    if not re.fullmatch(r"[A-Za-z0-9._:/-]{1,200}", value):
        raise ValueError("Use a simple served model name")
    return value


def events(lines):
    """Translate the single-choice SSE stream into the gateway's NDJSON format."""
    finish = usage = None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise RuntimeError("Expected a vLLM SSE data event")
        data = line[5:].strip()
        if data == b"[DONE]":
            if not finish or not isinstance(usage, dict):
                raise RuntimeError("Missing vLLM finish reason or token usage")
            prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(prompt) is not int or prompt < 0 or type(output) is not int or output < 1:
                raise RuntimeError("Invalid vLLM token counts")
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            event = dict(done=True, done_reason=finish, prompt_eval_count=prompt, eval_count=output)
            if type(cached) is int and 0 <= cached <= prompt:
                event["prompt_eval_cached_count"] = cached
            yield json.dumps(event).encode() + b"\n"
            return
        item = json.loads(data)
        if not isinstance(item, dict) or "error" in item:
            raise RuntimeError("vLLM reported a streaming error")
        if item.get("usage") is not None:
            usage = item["usage"]
        choices = item.get("choices")
        if not isinstance(choices, list) or len(choices) > 1:
            raise RuntimeError("Expected one vLLM choice")
        if not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
            raise RuntimeError("Missing chat delta")
        finish = choice.get("finish_reason") or finish
        text = choice["delta"].get("content")
        if text:
            if not isinstance(text, str):
                raise RuntimeError("Invalid chat text")
            yield json.dumps(dict(response=text, done=False)).encode() + b"\n"
    raise RuntimeError("vLLM stream ended before [DONE]")


def prefill(body, worker, headers, cancel):
    """Ask a trusted NIXL producer for a one-request transfer descriptor."""
    host, port = address(worker)
    client = HTTPConnection(host, port, timeout=120)
    probe = dict(body, stream=False, max_tokens=1,
                 kv_transfer_params=dict(do_remote_decode=True, do_remote_prefill=False,
                                         remote_engine_id=None, remote_block_ids=None,
                                         remote_host=None, remote_port=None))
    probe.pop("stream_options")
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(probe), headers)
        if cancel:
            cancel.attach(client.sock)
        with client.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Prefill HTTP {response.status}")
            result = json.loads(response.read(2**20))
        transfer = result.get("kv_transfer_params") if isinstance(result, dict) else None
        if (not isinstance(transfer, dict) or not transfer.get("remote_engine_id")
                or not isinstance(transfer.get("remote_block_ids"), list)
                or not transfer["remote_block_ids"] or type(transfer.get("remote_port")) is not int
                or not 1 <= transfer["remote_port"] <= 65535):
            raise RuntimeError("Prefill did not supply a usable KV transfer descriptor")
        # Only the configured producer may be contacted. Never accept client routing metadata.
        return dict(transfer, remote_host=host, do_remote_prefill=True, do_remote_decode=False)
    finally:
        client.close()


@contextmanager
def request(payload, worker, model, *, cancel=None, prefill_worker=None):
    body = dict(model=model_name(model), messages=[dict(role="user", content=payload["prompt"])],
                stream=True, stream_options=dict(include_usage=True), temperature=0,
                max_tokens=payload["options"]["num_predict"])
    start = perf_counter_ns()
    headers = {"Content-Type": "application/json"}
    if prefill_worker is not None:
        headers["X-Request-Id"] = uuid4().hex
        body["kv_transfer_params"] = prefill(body, prefill_worker, headers, cancel)
        if cancel:
            cancel.check()
    client = HTTPConnection(*address(worker), timeout=120)
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        if cancel:
            cancel.attach(client.sock)
        with client.getresponse() as response:
            if response.status != 200:
                error = Unavailable if response.status in (502, 503, 504) else RuntimeError
                raise error(f"vLLM HTTP {response.status}")
            yield events(response), start
    finally:
        client.close()


def generate(prompt, limit, on_text=None, *, worker=8000, model=MODEL):
    with request(generation_payload(prompt, limit), worker, model) as (lines, start):
        return read_stream(lines, start, on_text, timings=False)
