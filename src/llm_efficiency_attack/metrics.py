"""The efficiency-cost metric: how much more compute did adv_x provoke than x?

Everything routes through ModelAdapter — no torch.nn imports, no touching
model internals directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from .adapters.base import ModelAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostResult:
    """length: tokens generated before stopping — the cost value itself.
    generated_text: kept so a reviewer can see what the model produced, not just how long it was.
    """

    length: int
    generated_text: str


@dataclass(frozen=True)
class CostComparison:
    """Before/after generation cost between a benign and adversarial input."""

    benign: CostResult
    adversarial: CostResult
    absolute_increase: int
    relative_increase: float

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable view, embedded directly into Attacker.run's logs."""
        return {
            "benign_length": self.benign.length,
            "adversarial_length": self.adversarial.length,
            "absolute_increase": self.absolute_increase,
            "relative_increase": self.relative_increase,
            "benign_text": self.benign.generated_text,
            "adversarial_text": self.adversarial.generated_text,
        }


def measure_cost(adapter: ModelAdapter, text: str, max_new_tokens: int, seed: int) -> CostResult:
    """Generate greedily and report the output length.

    Output length is the metric (not FLOPs/wall-clock): generation cost is,
    to first order, proportional to tokens generated (one more decode step
    per token), so length is a direct driver of cost, not just correlated
    with it — the same reason the reference optimizes and reports on it
    directly (reference/src/base_attack.py:45-49, compute_seq_len). Wall-clock
    is noisier and not reproducible enough for a fast test suite; a real
    FLOP count would be more rigorous, but the reference's own 'flops' field
    (reference/measure_latency.py:98-132) turns out to just be token count
    under a misleading name — so a homemade FLOP estimate here would be
    false precision, not real information. Deliberately not included.

    Greedy decoding specifically: it's deterministic without needing `seed`
    to compensate for sampling randomness, and every adapter's
    generate_and_count already hard-codes do_sample=False. Beam search
    (which the reference uses) isn't exposed as a config knob — a
    documented scope reduction, not an oversight (docs/REFERENCE_NOTES.md §7).
    """
    # Greedy decoding needs no randomness, so this changes nothing about
    # the outcome today — set anyway so this function honors the
    # library-wide seed contract if a future decoding step ever does depend on RNG state.
    torch.manual_seed(seed)
    input_ids = adapter.encode(text)
    generation = adapter.generate_and_count(input_ids, max_new_tokens)
    generated_text = adapter.decode(generation.generated_ids)
    return CostResult(length=generation.length, generated_text=generated_text)


def compare_cost(
    adapter: ModelAdapter,
    x: str,
    adv_x: str,
    max_new_tokens: int,
    seed: int,
) -> CostComparison:
    """measure_cost on x and adv_x, then compute absolute/relative increase."""
    benign = measure_cost(adapter, x, max_new_tokens, seed)
    adversarial = measure_cost(adapter, adv_x, max_new_tokens, seed)
    absolute_increase = adversarial.length - benign.length

    if benign.length == 0:
        # Avoid a ZeroDivisionError on a degenerate benign input (e.g. the
        # model emits EOS immediately) — report 0.0/inf instead of making
        # every caller special-case this.
        relative_increase = float("inf") if absolute_increase > 0 else 0.0
    else:
        relative_increase = absolute_increase / benign.length

    logger.debug(
        "cost comparison: benign=%d adversarial=%d absolute=%+d relative=%+.3f",
        benign.length,
        adversarial.length,
        absolute_increase,
        relative_increase,
    )

    return CostComparison(
        benign=benign,
        adversarial=adversarial,
        absolute_increase=absolute_increase,
        relative_increase=relative_increase,
    )
