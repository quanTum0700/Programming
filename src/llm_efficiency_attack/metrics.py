"""The efficiency-cost metric: how much more compute did adv_x provoke than x?

Everything here goes through :class:`~llm_efficiency_attack.adapters.base.ModelAdapter`
— nothing in this module imports `torch.nn` or touches model internals
directly, per the adapter layer's purpose (see `adapters/base.py`).

**Why output length is the metric, not FLOPs or wall-clock time:**
Autoregressive generation's cost is, to first order, proportional to the
number of forward passes performed, which is exactly the number of tokens
generated (each new token costs one more decode step over a growing/cached
context). Decoded length is therefore not just *correlated* with compute
cost, it is the direct driver of it for a fixed model and fixed
per-token cost — which is also why the reference implementation optimizes
and reports on it directly (`reference/src/base_attack.py:45-49`,
`compute_seq_len`, feeding `select_best`'s `pred_len.argmax()`).

Wall-clock latency is a noisier proxy (contends with OS scheduling, thermal
throttling, other processes) and isn't reproducible enough for a CPU test
suite that needs to run in seconds. A true FLOP count would be the most
rigorous cost measure, but the reference implementation's own `'flops'`
field (`reference/measure_latency.py:98-132`) turns out, on inspection, to
just be decoded token count under a misleading name — it does not actually
invoke a FLOP-counting profiler anywhere. Given that even the reference
doesn't do real FLOP accounting, adding our own rough FLOP estimate here
would add false precision rather than real information, so this module
deliberately does not include one — output length is reported as what it
is, a direct and honest proxy, not dressed up as something more exact.

**Why greedy decoding specifically:** it is the only decoding strategy that
is both deterministic (no sampling, so `config["seed"]` doesn't have to
compensate for randomness in decoding itself) and supported by every
adapter's `generate_and_count` without extra configuration (see
`adapters/seq2seq.py` and `adapters/causal.py`, both hard-code
`do_sample=False`). Beam search, which the reference uses, is also
deterministic but is not exposed as a config knob here — it's an explicit,
documented scope reduction versus the reference, not an oversight; see
`docs/REFERENCE_NOTES.md` §7.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from .adapters.base import ModelAdapter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostResult:
    """The measured generation cost for a single input.

    Attributes:
        length: Number of tokens generated before stopping (EOS or
            ``max_new_tokens``). The cost-metric value itself.
        generated_text: The decoded generated text, kept for logging/review
            — a reviewer should be able to see *what* the model produced,
            not just how long it was.
    """

    length: int
    generated_text: str


@dataclass(frozen=True)
class CostComparison:
    """Before/after comparison of generation cost between a benign and adversarial input."""

    benign: CostResult
    adversarial: CostResult
    absolute_increase: int
    relative_increase: float

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable view, for embedding directly into `Attacker.run`'s `logs`."""
        return {
            "benign_length": self.benign.length,
            "adversarial_length": self.adversarial.length,
            "absolute_increase": self.absolute_increase,
            "relative_increase": self.relative_increase,
            "benign_text": self.benign.generated_text,
            "adversarial_text": self.adversarial.generated_text,
        }


def measure_cost(adapter: ModelAdapter, text: str, max_new_tokens: int, seed: int) -> CostResult:
    """Deterministically measure the generation cost of a single input.

    Args:
        adapter: The model adapter to generate through.
        text: The input text to measure.
        max_new_tokens: Hard cap on generated length, passed straight to
            `adapter.generate_and_count` — also the ceiling `length` can
            report, so a runaway attack cannot hang a test.
        seed: RNG seed. Greedy decoding (see module docstring) is already
            deterministic without any randomness, so seeding changes
            nothing about *this* call's outcome on CPU — it is set anyway
            (`torch.manual_seed`) so this function honors the library-wide
            "same config + same input => same result" contract even if a
            future adapter introduces a decoding step that does depend on
            RNG state (e.g. sampling-based tie-breaking).

    Returns:
        A :class:`CostResult` with the generated length and text.
    """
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
    """Measure and compare generation cost between a benign input and its adversarial counterpart.

    Args:
        adapter: The model adapter to generate through.
        x: The original, benign input text.
        adv_x: The adversarial (perturbed) input text.
        max_new_tokens: Passed through to :func:`measure_cost` for both inputs.
        seed: Passed through to :func:`measure_cost` for both inputs.

    Returns:
        A :class:`CostComparison`. ``relative_increase`` is
        ``absolute_increase / benign.length``; if the benign generation
        length is ``0`` (a degenerate case — e.g. the model emits EOS
        immediately), ``relative_increase`` is reported as ``0.0`` when
        there is no increase either, or ``float("inf")`` when there is one,
        rather than raising a `ZeroDivisionError` — a caller comparing costs
        should not have to special-case an unlucky benign input.
    """
    benign = measure_cost(adapter, x, max_new_tokens, seed)
    adversarial = measure_cost(adapter, adv_x, max_new_tokens, seed)
    absolute_increase = adversarial.length - benign.length

    if benign.length == 0:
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
