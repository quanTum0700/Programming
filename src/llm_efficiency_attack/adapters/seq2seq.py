"""Adapter for encoder-decoder (seq2seq) models, e.g. T5, MarianMT, BART.

Generalizes the reference's translate()/get_prediction() path
(reference/src/base_attack.py:51-69, reference/src/TranslateAPI.py) using
the public, stable transformers API instead of that file's copy of
generate() internals — see adapters/base.py's docstring for why.
"""

from __future__ import annotations

import torch

from .base import GenerationResult, ModelAdapter


class Seq2SeqAdapter(ModelAdapter):
    """Adapter for AutoModelForSeq2SeqLM-style encoder-decoder models."""

    def _shift_right(self, target_ids: torch.Tensor) -> torch.Tensor:
        # Reimplemented generically (not via T5's private `_shift_right`,
        # which not every seq2seq model class defines) using
        # config.decoder_start_token_id — the standard mechanism T5/BART's
        # own internal helpers implement the same way.
        decoder_start_token_id = self._model.config.decoder_start_token_id
        if decoder_start_token_id is None:
            decoder_start_token_id = self._model.config.pad_token_id
        if decoder_start_token_id is None:
            # No id to seed decoding with — guessing one would silently
            # produce a wrong forward pass, so fail loudly instead.
            raise ValueError(
                f"model {type(self._model).__name__} has neither "
                "config.decoder_start_token_id nor config.pad_token_id set; "
                "cannot construct decoder input ids for teacher forcing."
            )
        shifted = target_ids.new_zeros(target_ids.shape)
        shifted[..., 1:] = target_ids[..., :-1].clone()
        shifted[..., 0] = decoder_start_token_id
        return shifted

    def forward_from_embeddings(
        self, inputs_embeds: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        # Encoder consumes the perturbable source embeddings; decoder is
        # fed target_ids shifted right by one (standard teacher forcing).
        # logits[:, i, :] predicts target_ids[:, i]; gradients flow from
        # the logits back through the encoder into inputs_embeds.
        decoder_input_ids = self._shift_right(target_ids)
        outputs = self._model(inputs_embeds=inputs_embeds, decoder_input_ids=decoder_input_ids)
        return outputs.logits

    @torch.no_grad()
    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        sequence_ids = self._model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        # seq2seq generate() output does NOT include the source input — it
        # starts with the decoder-start token, then generated content.
        # Strip that one leading token so `length` counts only real output
        # (matches reference/src/base_attack.py:45-49's compute_seq_len).
        generated_ids = sequence_ids[:, 1:]
        return GenerationResult(
            sequence_ids=sequence_ids,
            generated_ids=generated_ids,
            length=generated_ids.shape[-1],
        )
