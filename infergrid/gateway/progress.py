"""Estimate unfinished decode work from streaming text and final Ollama counters."""

from dataclasses import dataclass

from .scheduler import DEFAULT_DECODE_NS


@dataclass
class DecodeHistory:
    """Per-worker estimates. Router locking serializes all updates."""

    ns_per_token: float = DEFAULT_DECODE_NS
    tokens_per_chunk: float = 1.0
    samples: int = 0

    def learn(self, tokens, duration, chunks):
        # Short replies (including warm-ups) have noisy rates. Give them less weight.
        weight = 0.25 * min(1.0, tokens / 16)
        self.ns_per_token += weight * (duration / tokens - self.ns_per_token)
        self.tokens_per_chunk += weight * (tokens / chunks - self.tokens_per_chunk)
        self.samples += 1


@dataclass(eq=False)
class StreamProgress:
    """One live reservation. Never retain prompt or response text."""

    cost_ns: int
    limit: int
    chunks: int = 0
    generated: float = 0
    first_ns: int | None = None
    first_count: float = 0
    live_ns_per_token: float | None = None
    done: bool = False

    def observe(self, event, now_ns, history):
        if self.done or "error" in event:
            return
        count = event.get("eval_count")
        counted = type(count) is int and 0 < count <= self.limit
        text = event.get("response")
        has_text = isinstance(text, str) and bool(text)
        if has_text:
            self.chunks += 1
        if counted:
            self.generated = count
        elif has_text:
            self.generated = min(self.limit, self.generated + history.tokens_per_chunk)

        if event.get("done") is True:
            self.done = True
            duration = event.get("eval_duration")
            # vLLM only reports token counts. Estimate service rate from the
            # observed interval, excluding the initial chunk and prefill.
            if duration is None and counted and self.chunks > 1 and self.first_ns is not None:
                duration = round((now_ns - self.first_ns) * self.chunks / (self.chunks - 1))
            if counted and self.chunks and type(duration) is int and 0 < duration < 2**63:
                history.learn(count, duration, self.chunks)
            return

        if not (counted or has_text):
            return
        if self.first_ns is None:
            self.first_ns, self.first_count = now_ns, self.generated
            return
        # Exclude prefill and waiting for the first text from live decode speed.
        delta = self.generated - self.first_count
        elapsed = now_ns - self.first_ns
        if delta >= 3 and elapsed > 0:
            self.live_ns_per_token = elapsed / delta

    def remaining_tokens(self):
        # A chunk may contain only part of a token. Keep unfinished streams visible.
        return 0 if self.done else max(1, self.limit - self.generated)

    def remaining_ns(self, history):
        if self.done:
            return 0
        rate = history.ns_per_token
        if self.first_ns is None:
            prefill = max(0, self.cost_ns - self.limit * DEFAULT_DECODE_NS)
            return round(prefill + self.limit * rate)
        if self.live_ns_per_token is not None:
            rate = (rate + self.live_ns_per_token) / 2
        return round(self.remaining_tokens() * rate)
