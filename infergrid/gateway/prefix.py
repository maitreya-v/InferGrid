"""Bounded, worker-local estimates of prefix reuse. Never store prompt text."""

from collections import OrderedDict
from hashlib import blake2b
from secrets import token_bytes
from time import monotonic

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
