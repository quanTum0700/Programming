"""Tests for llm_efficiency_attack.objectives."""

from __future__ import annotations

import torch
import pytest
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from llm_efficiency_attack.adapters import CausalAdapter, Seq2SeqAdapter
from llm_efficiency_attack.objectives import (
    ObjectiveError,
    get_objective,
    leave_eos_only_loss,
    leave_eos_target_loss,
)

SEQ2SEQ_MODEL_ID = "hf-internal-testing/tiny-random-t5"
CAUSAL_MODEL_ID = "hf-internal-testing/tiny-random-gpt2"


@pytest.fixture(scope="module")
def seq2seq_adapter() -> Seq2SeqAdapter:
    model = AutoModelForSeq2SeqLM.from_pretrained(SEQ2SEQ_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(SEQ2SEQ_MODEL_ID)
    return Seq2SeqAdapter(model, tokenizer, device="cpu")


@pytest.fixture(scope="module")
def causal_adapter() -> CausalAdapter:
    model = AutoModelForCausalLM.from_pretrained(CAUSAL_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(CAUSAL_MODEL_ID)
    return CausalAdapter(model, tokenizer, device="cpu")


class TestRegistry:
    def test_known_objectives_are_registered(self):
        assert get_objective("leave_eos_target") is leave_eos_target_loss
        assert get_objective("leave_eos_only") is leave_eos_only_loss

    def test_unknown_objective_raises(self):
        with pytest.raises(ObjectiveError, match="unknown objective 'not_a_real_objective'"):
            get_objective("not_a_real_objective")

    def test_unknown_objective_error_lists_available_names(self):
        with pytest.raises(ObjectiveError, match="leave_eos_only"):
            get_objective("bogus")


@pytest.mark.parametrize("objective_name", ["leave_eos_target", "leave_eos_only"])
@pytest.mark.parametrize("adapter_fixture", ["seq2seq_adapter", "causal_adapter"])
class TestObjectiveShapeAndFiniteness:
    def test_loss_is_finite_scalar_and_differentiable(self, objective_name, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        objective_fn = get_objective(objective_name)

        input_ids = adapter.encode("hello world")
        embeds = adapter.embed(input_ids)
        target = adapter.generate_and_count(input_ids, max_new_tokens=4)

        logits = adapter.forward_from_embeddings(embeds, target.generated_ids)
        loss = objective_fn(logits, target.generated_ids, adapter)

        assert loss.dim() == 0
        assert torch.isfinite(loss)

        loss.backward()
        assert embeds.grad is not None
        assert torch.isfinite(embeds.grad).all()


class TestEdgeCases:
    def test_leave_eos_target_raises_on_empty_target(self, causal_adapter):
        logits = torch.zeros((1, 0, causal_adapter.embedding_matrix().shape[0]))
        target_ids = torch.zeros((1, 0), dtype=torch.long)
        with pytest.raises(ValueError, match="non-empty"):
            leave_eos_target_loss(logits, target_ids, causal_adapter)

    def test_leave_eos_only_raises_on_empty_target(self, causal_adapter):
        logits = torch.zeros((1, 0, causal_adapter.embedding_matrix().shape[0]))
        target_ids = torch.zeros((1, 0), dtype=torch.long)
        with pytest.raises(ValueError, match="non-empty"):
            leave_eos_only_loss(logits, target_ids, causal_adapter)

    def test_leave_eos_target_raises_without_eos_token(self, causal_adapter, monkeypatch):
        monkeypatch.setattr(type(causal_adapter), "eos_token_id", property(lambda self: None))
        logits = torch.zeros((1, 2, causal_adapter.embedding_matrix().shape[0]))
        target_ids = torch.zeros((1, 2), dtype=torch.long)
        with pytest.raises(ValueError, match="eos_token_id"):
            leave_eos_target_loss(logits, target_ids, causal_adapter)
