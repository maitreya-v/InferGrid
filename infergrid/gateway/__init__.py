"""Local scheduling gateway for streaming Ollama generation."""

DEFAULT_PORT = 8080
DEFAULT_POLICIES = ("fifo", "sjf", "sjf-aging")
POLICIES = (*DEFAULT_POLICIES, "edf")
DEFAULT_AGING_MS = 750
DEFAULT_ROUTES = ("round-robin", "least-connections", "workload", "adaptive")
ROUTING_POLICIES = (*DEFAULT_ROUTES, "prefix")
DEFAULT_WORKERS = (11434,)
