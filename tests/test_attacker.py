"""End-to-end tests for llm_efficiency_attack.attacker.Attacker.

Uses the same tiny, randomly-initialized causal LM as earlier stages —
garbage translations, but a structurally real model, so these tests exercise
the actual wiring (config -> objective -> adapter -> perturbation -> metrics
-> logs), not a mock of it.
"""

from __future__ import annotations

import copy

import pytest
from transformers import AutoModelForCausalLM

from llm_efficiency_attack import Attacker
from llm_efficiency_attack.config import ConfigError
from llm_efficiency_attack.objectives import ObjectiveError

CAUSAL_MODEL_ID = "hf-internal-testing/tiny-random-gpt2"

BASE_CONFIG = {
    "seed": 0,
    "device": "cpu",
    "max_iterations": 3,
    "perturbation_budget": 2,
    "objective": "leave_eos_target",
    "max_new_tokens": 8,
    "candidates_per_position": 5,
}


@pytest.fixture(scope="module")
def attacker() -> Attacker:
    model = AutoModelForCausalLM.from_pretrained(CAUSAL_MODEL_ID)
    return Attacker(model)


class TestEndToEnd:
    def test_run_returns_adv_x_and_well_formed_logs(self, attacker):
        adv_x, logs = attacker.run("hello there general kenobi", copy.deepcopy(BASE_CONFIG))

        assert isinstance(adv_x, str)

        assert logs["config"] == {**BASE_CONFIG}
        assert isinstance(logs["iterations"], list)
        assert len(logs["iterations"]) >= 1
        assert logs["num_iterations_run"] == len(logs["iterations"])
        assert 0 <= logs["final_perturbation_size"] <= BASE_CONFIG["perturbation_budget"]
        assert logs["total_elapsed_seconds"] >= 0

        for entry in logs["iterations"]:
            assert set(entry) == {
                "iteration", "applied", "objective_value", "cost_length",
                "perturbation_size", "elapsed_seconds", "note",
            }
            assert isinstance(entry["applied"], bool)
            assert entry["cost_length"] >= 0
            assert entry["elapsed_seconds"] >= 0

        comparison = logs["cost_comparison"]
        assert set(comparison) == {
            "benign_length", "adversarial_length", "absolute_increase",
            "relative_increase", "benign_text", "adversarial_text",
        }

    def test_logs_are_json_serializable(self, attacker):
        import json

        _, logs = attacker.run("hello there general kenobi", copy.deepcopy(BASE_CONFIG))
        json.dumps(logs)  # raises if not serializable

    def test_stops_early_when_no_change_applied(self, attacker):
        # A budget of 0 means perturb_step short-circuits on iteration 0.
        config = {**BASE_CONFIG, "perturbation_budget": 1, "max_iterations": 50}
        _, logs = attacker.run("hi", config)
        # Either it stops well before 50 iterations (no eligible/improving
        # candidates forever) or it stops once the budget is used up —
        # either way it must not run all 50.
        assert logs["num_iterations_run"] < 50


class TestBudgetRespected:
    @pytest.mark.parametrize("budget", [1, 2, 5])
    def test_final_perturbation_size_never_exceeds_budget(self, attacker, budget):
        config = {**BASE_CONFIG, "perturbation_budget": budget}
        _, logs = attacker.run("hello there general kenobi you are a bold one", config)
        assert logs["final_perturbation_size"] <= budget


class TestDeterminism:
    def test_same_input_and_config_produce_identical_result(self, attacker):
        config = copy.deepcopy(BASE_CONFIG)
        adv_x_1, logs_1 = attacker.run("hello there general kenobi", copy.deepcopy(config))
        adv_x_2, logs_2 = attacker.run("hello there general kenobi", copy.deepcopy(config))

        assert adv_x_1 == adv_x_2
        assert logs_1["final_perturbation_size"] == logs_2["final_perturbation_size"]
        assert logs_1["cost_comparison"] == logs_2["cost_comparison"]

        # Timing fields are expected to differ between runs; compare everything else.
        def _strip_timing(iterations):
            return [{k: v for k, v in entry.items() if k != "elapsed_seconds"} for entry in iterations]

        assert _strip_timing(logs_1["iterations"]) == _strip_timing(logs_2["iterations"])


class TestErrorHandling:
    def test_invalid_config_raises_config_error(self, attacker):
        with pytest.raises(ConfigError):
            attacker.run("hello", {"perturbation_budget": -1})

    def test_unknown_objective_raises_objective_error(self, attacker):
        with pytest.raises(ObjectiveError):
            attacker.run("hello", {**BASE_CONFIG, "objective": "not_a_real_objective"})

    def test_model_without_name_or_path_raises_value_error(self):
        class _FakeModel:
            pass

        with pytest.raises(ValueError, match="could not resolve a tokenizer"):
            Attacker(_FakeModel())
