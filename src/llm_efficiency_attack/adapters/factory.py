"""Factory: pick the right adapter for an arbitrary Hugging Face model.

The one function that makes the library model-agnostic in practice: a new
architecture family needs one adapter class + one branch here; the attack
core never changes.
"""

from __future__ import annotations

from .base import ModelAdapter
from .causal import CausalAdapter
from .seq2seq import Seq2SeqAdapter


class UnsupportedModelError(TypeError):
    """Raised when a model is not a generative HF model this library can attack."""


def build_adapter(model: object, tokenizer: object, device: str) -> ModelAdapter:
    """Return a Seq2SeqAdapter or CausalAdapter, based on model.config.is_encoder_decoder.

    Raises UnsupportedModelError (naming what was found) if model has no
    `.config`, or isn't generation-capable (e.g. an encoder-only model like BERT).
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
