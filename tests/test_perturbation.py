"""Tests for llm_efficiency_attack.perturbation.

Budget/determinism are tested end-to-end against a real tiny model (the
thing that actually matters: does the *whole pipeline* honor the contract).
The edge cases (no EOS, no improving candidate, no eligible positions, MPS
fallback) are tested via monkeypatching so they're deterministic and don't
depend on a randomly-initialized tiny model happening to exhibit them.
"""

from __future__ import annotations

import torch
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_efficiency_attack import perturbation
from llm_efficiency_attack.adapters import CausalAdapter
from llm_efficiency_attack.adapters.base import GenerationResult
from llm_efficiency_attack.objectives import get_objective

CAUSAL_MODEL_ID = "hf-internal-testing/tiny-random-gpt2"
OBJECTIVE = get_objective("leave_eos_target")


@pytest.fixture(scope="module")
def causal_adapter() -> CausalAdapter:
    model = AutoModelForCausalLM.from_pretrained(CAUSAL_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(CAUSAL_MODEL_ID)
    return CausalAdapter(model, tokenizer, device="cpu")


class TestBudgetEnforcement:
    def test_modified_positions_never_exceeds_budget(self, causal_adapter):
        ids = causal_adapter.encode("hello there general kenobi you are a bold one")
        modified: frozenset[int] = frozenset()
        budget = 2

        for _ in range(6):  # deliberately more iterations than the budget allows
            result = perturbation.perturb_step(
                causal_adapter, ids, OBJECTIVE, modified, budget,
                max_new_tokens=4, candidates_per_position=10, seed=0,
            )
            assert len(result.modified_positions) <= budget
            ids, modified = result.ids, result.modified_positions

        assert len(modified) <= budget

    def test_budget_exhausted_short_circuits_without_computing_gradient(self, causal_adapter, monkeypatch):
        def _fail(*args, **kwargs):
            raise AssertionError("gradient should not be computed once budget is exhausted")

        monkeypatch.setattr(perturbation, "_compute_gradient", _fail)
        ids = causal_adapter.encode("hello world")
        result = perturbation.perturb_step(
            causal_adapter, ids, OBJECTIVE, frozenset({0, 1}), perturbation_budget=2,
            max_new_tokens=4, candidates_per_position=10, seed=0,
        )
        assert result.applied is False
        assert "budget exhausted" in result.note


class TestDeterminism:
    def test_same_inputs_produce_identical_result(self, causal_adapter):
        ids = causal_adapter.encode("hello there general kenobi")
        kwargs = dict(
            objective_fn=OBJECTIVE, modified_positions=frozenset(),
            perturbation_budget=2, max_new_tokens=4, candidates_per_position=10, seed=0,
        )
        first = perturbation.perturb_step(causal_adapter, ids, **kwargs)
        second = perturbation.perturb_step(causal_adapter, ids, **kwargs)

        assert first.applied == second.applied
        assert torch.equal(first.ids, second.ids)
        assert first.objective_value == second.objective_value
        assert first.cost_length == second.cost_length
        assert first.modified_positions == second.modified_positions


class TestNoEligiblePositions:
    def test_all_positions_already_modified_degrades_gracefully(self, causal_adapter):
        ids = causal_adapter.encode("hi")
        all_positions = frozenset(range(ids.shape[1]))
        result = perturbation.perturb_step(
            causal_adapter, ids, OBJECTIVE, all_positions, perturbation_budget=100,
            max_new_tokens=4, candidates_per_position=10, seed=0,
        )
        assert result.applied is False
        assert "no eligible" in result.note
        assert torch.equal(result.ids, ids)


class TestNoImprovingCandidate:
    def test_select_best_returns_none_when_nothing_improves(self, causal_adapter, monkeypatch):
        ids = causal_adapter.encode("hello world")

        def _flat_generate_and_count(input_ids, max_new_tokens):
            # Every candidate reports exactly the same length as the input -> never a strict improvement.
            return GenerationResult(sequence_ids=input_ids, generated_ids=input_ids, length=3)

        monkeypatch.setattr(causal_adapter, "generate_and_count", _flat_generate_and_count)
        result = perturbation.perturb_step(
            causal_adapter, ids, OBJECTIVE, frozenset(), perturbation_budget=5,
            max_new_tokens=4, candidates_per_position=10, seed=0,
        )
        assert result.applied is False
        assert "no candidate improved" in result.note
        assert result.candidates_considered > 0


class TestNoEosToken:
    def test_missing_eos_token_degrades_gracefully(self, causal_adapter, monkeypatch):
        monkeypatch.setattr(type(causal_adapter), "eos_token_id", property(lambda self: None))
        ids = causal_adapter.encode("hello world")
        result = perturbation.perturb_step(
            causal_adapter, ids, OBJECTIVE, frozenset(), perturbation_budget=5,
            max_new_tokens=4, candidates_per_position=10, seed=0,
        )
        assert result.applied is False
        assert "objective computation failed" in result.note
        assert "eos_token_id" in result.note


class TestMpsFallback:
    def test_mps_unsupported_op_falls_back_to_cpu_with_warning(self, causal_adapter, monkeypatch):
        monkeypatch.setattr(type(causal_adapter), "device", property(lambda self: torch.device("mps")))

        call_count = {"n": 0}
        real_impl = perturbation._compute_gradient_impl

        def _flaky_impl(adapter, ids, objective_fn, max_new_tokens):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError(
                    "The operator 'aten::embedding_backward' is not currently "
                    "implemented for the MPS device."
                )
            return real_impl(adapter, ids, objective_fn, max_new_tokens)

        monkeypatch.setattr(perturbation, "_compute_gradient_impl", _flaky_impl)
        ids = causal_adapter.encode("hello world")

        with pytest.warns(UserWarning, match="falling back to CPU"):
            grad, objective_value, length = perturbation._compute_gradient(
                causal_adapter, ids, OBJECTIVE, max_new_tokens=4, seed=0
            )

        assert call_count["n"] == 2
        assert torch.isfinite(grad).all()

    def test_non_mps_runtime_error_is_not_swallowed(self, causal_adapter, monkeypatch):
        def _always_fail(adapter, ids, objective_fn, max_new_tokens):
            raise RuntimeError("some unrelated failure")

        monkeypatch.setattr(perturbation, "_compute_gradient_impl", _always_fail)
        ids = causal_adapter.encode("hello world")
        with pytest.raises(RuntimeError, match="some unrelated failure"):
            perturbation._compute_gradient(causal_adapter, ids, OBJECTIVE, max_new_tokens=4, seed=0)
