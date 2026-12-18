"""Local scheduling gateway for streaming Ollama generation."""

DEFAULT_PORT = 8080
POLICIES = ("fifo", "sjf", "sjf-aging")
DEFAULT_AGING_MS = 750
