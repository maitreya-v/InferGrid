"""Local scheduling gateway for streaming Ollama generation."""

DEFAULT_PORT = 8080
POLICIES = ("fifo", "sjf", "sjf-aging")
DEFAULT_AGING_MS = 750
DEFAULT_ROUTES = ("round-robin", "least-connections", "workload", "adaptive")
ROUTING_POLICIES = (*DEFAULT_ROUTES, "prefix")
DEFAULT_WORKERS = (11434,)
