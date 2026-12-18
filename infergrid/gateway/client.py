"""Read gateway timings separately from Ollama generation counters."""

from ..backends.ollama import generation_payload, local_request, read_stream


def generate_via_gateway(port, prompt, limit, on_text=None):
    payload = generation_payload(prompt, limit)
    with local_request(payload, gateway_port=port) as (response, start):
        try:
            wait_ns = int(response.getheader("X-InferGrid-Queue-Ns", ""))
            concurrency = int(response.getheader("X-InferGrid-Concurrency", ""))
            queue_size = int(response.getheader("X-InferGrid-Queue-Size", ""))
            if wait_ns < 0 or concurrency < 1 or queue_size < 0:
                raise ValueError
        except ValueError as exc:
            raise RuntimeError("Invalid gateway headers. Check the InferGrid port.") from exc
        return read_stream(response, start, on_text), wait_ns / 1e6, concurrency, queue_size
