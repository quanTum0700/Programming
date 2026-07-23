"""Factory: pick the right adapter for an arbitrary Hugging Face model.

This is the one function that makes the library model-agnostic in practice —
`Attacker.__init__` calls this and nothing else to go from "a model object"
to "something the attack core can use." Supporting a new architecture family
means adding one adapter class and one branch here; the attack core
(`attacker.py`, and later `objectives.py`/`perturbation.py`) never changes.
"""

from __future__ import annotations

from .base import ModelAdapter
from .causal import CausalAdapter
from .seq2seq import Seq2SeqAdapter


class UnsupportedModelError(TypeError):
    """Raised when a model is not a generative HF model this library can attack."""


def build_adapter(model: object, tokenizer: object, device: str) -> ModelAdapter:
    """Inspect a Hugging Face model and construct the matching adapter.

    Args:
        model: A loaded Hugging Face model. Must be a `PreTrainedModel`
            capable of generation (`model.can_generate()`), either
            encoder-decoder (seq2seq) or decoder-only (causal).
        tokenizer: The model's matching tokenizer.
        device: ``"cpu"`` or ``"mps"``.

    Returns:
        A :class:`~llm_efficiency_attack.adapters.seq2seq.Seq2SeqAdapter` if
        ``model.config.is_encoder_decoder`` is ``True``, otherwise a
        :class:`~llm_efficiency_attack.adapters.causal.CausalAdapter`.

    Raises:
        UnsupportedModelError: If ``model`` has no ``config`` attribute, is
            not generation-capable (e.g. an encoder-only model like BERT), or
            otherwise isn't a HF model this library knows how to attack. The
            error names what was found and what was expected.
    """
    config = getattr(model, "config", None)
    if config is None:
        raise UnsupportedModelError(
            f"expected a Hugging Face PreTrainedModel with a `.config` "
            f"attribute, got {type(model).__name__}"
        )

    can_generate = getattr(model, "can_generate", None)
    if can_generate is None or not callable(can_generate) or not can_generate():
        raise UnsupportedModelError(
            f"model {type(model).__name__} is not generation-capable "
            "(model.can_generate() is False or missing) — this library "
            "attacks autoregressive generation, so encoder-only models "
            "(e.g. BERT-style classifiers) are not supported."
        )

    if getattr(config, "is_encoder_decoder", False):
        return Seq2SeqAdapter(model, tokenizer, device)
    return CausalAdapter(model, tokenizer, device)
