"""Read gateway scheduling decisions separately from Ollama generation counters."""

from dataclasses import dataclass

from ..backends.endpoints import endpoint
from ..backends.vllm import model_name
from ..backends.ollama import MODEL, Observation, generation_payload, local_request, read_stream
from . import DEFAULT_WORKERS, POLICIES, ROUTING_POLICIES


@dataclass(frozen=True)
class Settings:
    policy: str
    concurrency: int
    queue_size: int
    aging_ms: int | None
    workers: tuple[int | str, ...] = DEFAULT_WORKERS
    routing: str = "round-robin"
    engine: str = "ollama"
    model: str = MODEL
    predictive: bool = False


@dataclass(frozen=True)
class GatewayResponse:
    observation: Observation
    wait_ms: float
    settings: Settings
    estimated_cost_ms: float | None
    worker_port: int | str
    worker_active_before: int | None
    worker_work_ms_before: float | None
    worker_static_ms_before: float | None
    prefix_tokens: int | None = None


def generate_via_gateway(port, prompt, limit, on_text=None, *, budget_ms=None):
    payload = generation_payload(prompt, limit)
    # Let the gateway select its configured model and report the identity in headers.
    payload.pop("model")
    with local_request(payload, gateway_port=port, budget_ms=budget_ms) as (response, start):
        try:
            wait_ns = int(response.getheader("X-InferGrid-Queue-Ns", ""))
            concurrency = int(response.getheader("X-InferGrid-Concurrency", ""))
            queue_size = int(response.getheader("X-InferGrid-Queue-Size", ""))
            # The original gateway supported FIFO only and omitted policy headers.
            policy = response.getheader("X-InferGrid-Policy", "fifo")
            # Gateways from before worker selection always forwarded to port 11434.
            routing = response.getheader("X-InferGrid-Routing", "round-robin")
            engine = response.getheader("X-InferGrid-Engine", "ollama")
            model = model_name(response.getheader("X-InferGrid-Model", MODEL))
            workers = tuple(map(endpoint, response.getheader("X-InferGrid-Workers", "11434").split(",")))
            worker = endpoint(response.getheader("X-InferGrid-Worker", "11434"))
            if (routing not in ROUTING_POLICIES or worker not in workers
                    or len(workers) != len(set(workers)) or engine not in ("ollama", "vllm")):
                raise ValueError
            prefix = int(response.getheader("X-InferGrid-Prefix-Tokens", "0")) if routing in ("prefix", "calibrated") else None
            if prefix is not None and prefix < 0:
                raise ValueError
            active = response.getheader("X-InferGrid-Active-Before")
            work = response.getheader("X-InferGrid-Work-Before-Ns")
            if active is not None or work is not None:
                active, work = int(active or ""), int(work or "")
                if not 0 <= active < concurrency or work < 0:
                    raise ValueError
            static = response.getheader("X-InferGrid-Static-Before-Ns")
            if static is not None:
                static = int(static)
                if static < 0:
                    raise ValueError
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
        predictive = response.getheader("X-InferGrid-Predictive", "0") == "1"
        settings = Settings(policy, concurrency, queue_size, aging_ms, workers, routing, engine, model, predictive)
        return GatewayResponse(read_stream(response, start, on_text, timings=engine == "ollama"), wait_ns / 1e6, settings,
                               cost_ns / 1e6 if cost_ns is not None else None, worker, active,
                               work / 1e6 if work is not None else None,
                               static / 1e6 if static is not None else None, prefix)
