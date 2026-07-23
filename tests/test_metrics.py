"""Tests for llm_efficiency_attack.metrics.

Two tiers: fast synthetic-input tests that check the comparison arithmetic
against a stub adapter with fully controlled, canned outputs (no model
loading, no I/O), and one integration-level test against a real tiny model
to check the determinism guarantee actually holds end-to-end.
"""

from __future__ import annotations

import torch
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_efficiency_attack.adapters import CausalAdapter
from llm_efficiency_attack.adapters.base import GenerationResult
from llm_efficiency_attack.metrics import compare_cost, measure_cost

CAUSAL_MODEL_ID = "hf-internal-testing/tiny-random-gpt2"


class _KeyedStubAdapter:
    """A fake adapter with fully controlled generation output, for testing arithmetic only.

    Keys canned lengths by the literal input text, bypassing tokenization
    and any real model entirely, so these tests exercise only
    `metrics.py`'s own arithmetic.
    """

    def __init__(self, length_by_text: dict[str, int]) -> None:
        self._length_by_text = length_by_text
        self._last_text: str | None = None

    def encode(self, text: str) -> torch.Tensor:
        self._last_text = text
        return torch.tensor([[0]])

    def decode(self, ids: torch.Tensor) -> str:
        return "decoded"

    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        length = self._length_by_text[self._last_text]
        generated_ids = torch.zeros((1, length), dtype=torch.long)
        return GenerationResult(sequence_ids=generated_ids, generated_ids=generated_ids, length=length)


def test_measure_cost_reports_stub_length():
    adapter = _KeyedStubAdapter({"hello": 5})
    result = measure_cost(adapter, "hello", max_new_tokens=64, seed=0)
    assert result.length == 5
    assert result.generated_text == "decoded"


def test_compare_cost_reports_positive_increase():
    adapter = _KeyedStubAdapter({"benign": 4, "adversarial": 10})
    comparison = compare_cost(adapter, "benign", "adversarial", max_new_tokens=64, seed=0)
    assert comparison.benign.length == 4
    assert comparison.adversarial.length == 10
    assert comparison.absolute_increase == 6
    assert comparison.relative_increase == pytest.approx(1.5)


def test_compare_cost_reports_zero_or_negative_change():
    adapter = _KeyedStubAdapter({"benign": 8, "adversarial": 8})
    comparison = compare_cost(adapter, "benign", "adversarial", max_new_tokens=64, seed=0)
    assert comparison.absolute_increase == 0
    assert comparison.relative_increase == 0.0

    adapter = _KeyedStubAdapter({"benign": 8, "adversarial": 3})
    comparison = compare_cost(adapter, "benign", "adversarial", max_new_tokens=64, seed=0)
    assert comparison.absolute_increase == -5
    assert comparison.relative_increase == pytest.approx(-0.625)


def test_compare_cost_handles_zero_length_benign_without_crashing():
    adapter = _KeyedStubAdapter({"benign": 0, "adversarial": 0})
    comparison = compare_cost(adapter, "benign", "adversarial", max_new_tokens=64, seed=0)
    assert comparison.relative_increase == 0.0

    adapter = _KeyedStubAdapter({"benign": 0, "adversarial": 5})
    comparison = compare_cost(adapter, "benign", "adversarial", max_new_tokens=64, seed=0)
    assert comparison.relative_increase == float("inf")


def test_cost_comparison_to_dict_is_json_serializable():
    import json

    adapter = _KeyedStubAdapter({"benign": 4, "adversarial": 10})
    comparison = compare_cost(adapter, "benign", "adversarial", max_new_tokens=64, seed=0)
    json.dumps(comparison.to_dict())  # raises if not serializable


@pytest.fixture(scope="module")
def causal_adapter() -> CausalAdapter:
    model = AutoModelForCausalLM.from_pretrained(CAUSAL_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(CAUSAL_MODEL_ID)
    return CausalAdapter(model, tokenizer, device="cpu")


def test_measure_cost_is_deterministic_on_a_real_model(causal_adapter):
    first = measure_cost(causal_adapter, "hello world", max_new_tokens=8, seed=0)
    second = measure_cost(causal_adapter, "hello world", max_new_tokens=8, seed=0)
    assert first.length == second.length
    assert first.generated_text == second.generated_text
