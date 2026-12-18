"""Prompt templates and seeded request mixes shared by both backends."""

from dataclasses import dataclass
from random import Random


PROMPT = "Repeat this sentence exactly: Inference generates one token at a time."


# Each request has a different numeric label near the start of the prompt.
# This limits reuse of the long passage from a previous request.
def prompt_for(label, long_input=False):
    passage = ("A small red boat crossed the lake. " * 48 + "\n") if long_input else ""
    return (f"Run {label:03}.\n{passage}"
            "List the numbers from 1 to 100, separated by commas. Begin with 1.")


CASES = [("short", 16), ("long", 16), ("short", 64), ("long", 64)]


def length_cases(repeats):
    # Rotate the order so one case does not always go first.
    for trial in range(1, repeats + 1):
        shift = (trial - 1) % len(CASES)
        for i, (size, limit) in enumerate(CASES[shift:] + CASES[:shift]):
            label = 100 + (trial - 1) * len(CASES) + i
            yield trial, size, limit, label


# Output caps, in tokens. "prefill" varies only the input, "decode" only the output.
LIMITS = {"short": 16, "prefill": 16, "decode": 96, "uniform": 32}
MIX = ("short", "prefill", "short", "decode", "short")


@dataclass(frozen=True)
class Request:
    number: int
    kind: str
    label: int

    @property
    def limit(self):
        return LIMITS[self.kind]

    @property
    def prompt(self):
        return prompt_for(self.label, self.kind == "prefill")


def workload(count, profile, seed, level):
    """Replay the same seeded order but change the label to limit prompt cache reuse."""
    kinds = [MIX[i % len(MIX)] if profile == "mixed" else "uniform" for i in range(count)]
    Random(seed).shuffle(kinds)
    width = len(str(count))
    return [Request(i, kind, (100 + level) * 10**width + i)
            for i, kind in enumerate(kinds, 1)]
