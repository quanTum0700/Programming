"""Tests for the model adapter layer.

Model ids were verified to exist on the Hugging Face Hub via the Hub API
before use (see docs/PROGRESS.md, Stage 3) — not assumed from memory.
`hf-internal-testing/tiny-random-*` models are randomly initialized (garbage
outputs, but structurally correct), which is exactly what's needed here:
these tests assert the *adapter interface* works, not that the underlying
model produces meaningful translations. First run downloads a few hundred KB
per model from the Hub; subsequent runs use the local HF cache and complete
in seconds on CPU.
"""

from __future__ import annotations

import torch
import pytest
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from llm_efficiency_attack.adapters import (
    CausalAdapter,
    Seq2SeqAdapter,
    UnsupportedModelError,
    build_adapter,
)
from llm_efficiency_attack.adapters.base import resolve_device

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


class TestResolveDevice:
    def test_cpu_passthrough(self):
        assert resolve_device("cpu") == torch.device("cpu")

    def test_mps_falls_back_to_cpu_when_unavailable(self, monkeypatch):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        with pytest.warns(UserWarning, match="falling back to CPU"):
            device = resolve_device("mps")
        assert device == torch.device("cpu")


@pytest.mark.parametrize("adapter_fixture", ["seq2seq_adapter", "causal_adapter"])
class TestSharedAdapterInterface:
    """Every assertion here must hold for BOTH architectures — that's the point of the interface."""

    def test_eos_token_id_is_int(self, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        assert isinstance(adapter.eos_token_id, int)

    def test_embedding_matrix_shape(self, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        matrix = adapter.embedding_matrix()
        assert matrix.dim() == 2
        assert matrix.shape[0] == len(adapter.tokenizer)

    def test_encode_decode_roundtrip_shape(self, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        ids = adapter.encode("hello world")
        assert ids.dim() == 2
        assert ids.shape[0] == 1
        assert ids.shape[1] > 0
        text = adapter.decode(ids)
        assert isinstance(text, str)

    def test_embed_returns_gradient_tracked_leaf(self, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        ids = adapter.encode("hello world")
        embeds = adapter.embed(ids)
        assert embeds.shape == (1, ids.shape[1], adapter.embedding_matrix().shape[1])
        assert embeds.requires_grad
        assert embeds.is_leaf

    def test_generate_and_count_reports_positive_length(self, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        ids = adapter.encode("hello world")
        result = adapter.generate_and_count(ids, max_new_tokens=8)
        assert result.length == result.generated_ids.shape[-1]
        assert result.length > 0
        assert result.length <= 8

    def test_forward_from_embeddings_is_differentiable(self, adapter_fixture, request):
        adapter = request.getfixturevalue(adapter_fixture)
        ids = adapter.encode("hello world")
        embeds = adapter.embed(ids)
        target = adapter.generate_and_count(ids, max_new_tokens=4)
        logits = adapter.forward_from_embeddings(embeds, target.generated_ids)

        assert logits.shape[0] == 1
        assert logits.shape[1] == target.generated_ids.shape[-1]
        assert logits.shape[2] == adapter.embedding_matrix().shape[0]

        logits.sum().backward()
        assert embeds.grad is not None
        assert embeds.grad.shape == embeds.shape
        assert not torch.all(embeds.grad == 0)


class TestFactory:
    def test_builds_seq2seq_adapter_for_encoder_decoder_model(self):
        model = AutoModelForSeq2SeqLM.from_pretrained(SEQ2SEQ_MODEL_ID)
        tokenizer = AutoTokenizer.from_pretrained(SEQ2SEQ_MODEL_ID)
        adapter = build_adapter(model, tokenizer, device="cpu")
        assert isinstance(adapter, Seq2SeqAdapter)

    def test_builds_causal_adapter_for_decoder_only_model(self):
        model = AutoModelForCausalLM.from_pretrained(CAUSAL_MODEL_ID)
        tokenizer = AutoTokenizer.from_pretrained(CAUSAL_MODEL_ID)
        adapter = build_adapter(model, tokenizer, device="cpu")
        assert isinstance(adapter, CausalAdapter)

    def test_rejects_object_without_config(self):
        with pytest.raises(UnsupportedModelError, match="`.config`"):
            build_adapter(object(), tokenizer=None, device="cpu")

    def test_rejects_non_generative_model(self):
        class FakeConfig:
            is_encoder_decoder = False

        class FakeModel:
            config = FakeConfig()

            def can_generate(self) -> bool:
                return False

        with pytest.raises(UnsupportedModelError, match="not generation-capable"):
            build_adapter(FakeModel(), tokenizer=None, device="cpu")
