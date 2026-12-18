"""Read gateway scheduling decisions separately from Ollama generation counters."""

from dataclasses import dataclass

from ..backends.ollama import Observation, generation_payload, local_request, read_stream
from . import POLICIES


@dataclass(frozen=True)
class Settings:
    policy: str
    concurrency: int
    queue_size: int
    aging_ms: int | None


@dataclass(frozen=True)
class GatewayResponse:
    observation: Observation
    wait_ms: float
    settings: Settings
    estimated_cost_ms: float | None


def generate_via_gateway(port, prompt, limit, on_text=None):
    payload = generation_payload(prompt, limit)
    with local_request(payload, gateway_port=port) as (response, start):
        try:
            wait_ns = int(response.getheader("X-InferGrid-Queue-Ns", ""))
            concurrency = int(response.getheader("X-InferGrid-Concurrency", ""))
            queue_size = int(response.getheader("X-InferGrid-Queue-Size", ""))
            # The original gateway supported FIFO only and omitted policy headers.
            policy = response.getheader("X-InferGrid-Policy", "fifo")
            cost = response.getheader("X-InferGrid-Cost-Ns")
            cost_ns = int(cost) if cost is not None else None
            aging_ms = None
            if policy == "sjf-aging":
                aging_ms = int(response.getheader("X-InferGrid-Aging-Ms", ""))
                if aging_ms <= 0:
                    raise ValueError
            if wait_ns < 0 or concurrency < 1 or queue_size < 0 or policy not in POLICIES:
                raise ValueError
            if cost_ns is not None and cost_ns <= 0:
                raise ValueError
        except ValueError as exc:
            raise RuntimeError("Invalid gateway headers. Check the InferGrid port.") from exc
        settings = Settings(policy, concurrency, queue_size, aging_ms)
        return GatewayResponse(read_stream(response, start, on_text), wait_ns / 1e6, settings,
                               cost_ns / 1e6 if cost_ns is not None else None)
