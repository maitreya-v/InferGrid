"""Bounded, worker-local estimates of prefix reuse. Never store prompt text."""

from collections import OrderedDict
from hashlib import blake2b
from secrets import token_bytes
from time import monotonic

from .scheduler import PREFILL_NS

_KEY = token_bytes(16)
BLOCK_CHARS = 64


def blocks(prompt):
    """Hash cumulative, full blocks so a shared suffix cannot count as a prefix."""
    digest = blake2b(key=_KEY, digest_size=16)
    result = []
    for end in range(BLOCK_CHARS, len(prompt) + 1, BLOCK_CHARS):
        digest.update(prompt[end - BLOCK_CHARS:end].encode())
        result.append(digest.digest())
    return tuple(result)


class PrefixIndex:
    def __init__(self, capacity=4096, ttl=120):
        self.capacity = capacity
        self.ttl = ttl
        self.entries = OrderedDict()

    def remember(self, keys):
        expiry = monotonic() + self.ttl
        for key in keys:
            self.entries[key] = expiry
            self.entries.move_to_end(key)
            if len(self.entries) > self.capacity:
                self.entries.popitem(last=False)

    def tokens(self, keys):
        now = monotonic()
        # Each digest identifies the entire prefix through that block.
        for i in range(len(keys), 0, -1):
            if self.entries.get(keys[i - 1], 0) > now:
                return i * BLOCK_CHARS // 4
        return 0


class PrefillHistory:
    """Estimate prefill on a worker and discount hits that failed to materialize."""

    def __init__(self):
        self.ns_per_token = float(PREFILL_NS)
        self.confidence = 1.0
        self.samples = 0

    def learn(self, event, predicted):
        total = event.get("prompt_eval_count")
        cached = event.get("prompt_eval_cached_count")
        duration = event.get("prompt_eval_duration")
        if not (type(total) is int and type(cached) is int and 0 <= cached <= total < 2**31):
            return
        if predicted:
            hit = min(1.0, cached / predicted)
            self.confidence += .25 * (hit - self.confidence)
        fresh = total - cached
        # Tiny prefills are dominated by fixed costs. Limit the impact of stalls.
        if fresh >= 32 and type(duration) is int and 0 < duration < 2**63:
            sample = max(self.ns_per_token / 4, min(self.ns_per_token * 4, duration / fresh))
            self.ns_per_token += .25 * (sample - self.ns_per_token)
            self.samples += 1

    def estimate(self, tokens, reused):
        return round(max(0, tokens - self.confidence * reused) * self.ns_per_token)
