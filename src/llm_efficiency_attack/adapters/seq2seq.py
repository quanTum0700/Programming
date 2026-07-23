"""Adapter for encoder-decoder (seq2seq) models, e.g. T5, MarianMT, BART.

Generalizes the reference's `translate()`/`get_prediction()` path
(`reference/src/base_attack.py:51-69`, `reference/src/TranslateAPI.py`) using
the public, stable `transformers` API instead of that file's copy of
`generate()` internals — see `adapters/base.py`'s module docstring for why.
"""

from __future__ import annotations

import torch

from .base import GenerationResult, ModelAdapter


class Seq2SeqAdapter(ModelAdapter):
    """Adapter for `AutoModelForSeq2SeqLM`-style encoder-decoder models."""

    def _shift_right(self, target_ids: torch.Tensor) -> torch.Tensor:
        """Build decoder input ids by right-shifting the target and prepending the start token.

        Reimplemented generically rather than relying on model-specific
        private helpers like T5's `model._shift_right` (which not every
        encoder-decoder model class defines), so this works for any HF
        seq2seq model that exposes `config.decoder_start_token_id` — the
        standard mechanism (same convention T5/BART's own `_shift_right`
        implement internally).

        Raises:
            ValueError: If the model config exposes no decoder start token
                and no pad token to fall back to — without one, there is no
                way to construct valid decoder input, and guessing one would
                silently produce a wrong forward pass rather than failing
                loudly.
        """
        decoder_start_token_id = self._model.config.decoder_start_token_id
        if decoder_start_token_id is None:
            decoder_start_token_id = self._model.config.pad_token_id
        if decoder_start_token_id is None:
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
        """Encode `inputs_embeds`, teacher-force `target_ids` through the decoder.

        A single call to `model(inputs_embeds=..., decoder_input_ids=...)`:
        the encoder consumes the perturbable source embeddings, the decoder
        is fed the target sequence shifted right by one (standard seq2seq
        teacher forcing), and `.logits[:, i, :]` is the model's prediction
        for `target_ids[:, i]`. Gradients flow from the returned logits back
        through the encoder into `inputs_embeds`.
        """
        decoder_input_ids = self._shift_right(target_ids)
        outputs = self._model(inputs_embeds=inputs_embeds, decoder_input_ids=decoder_input_ids)
        return outputs.logits

    @torch.no_grad()
    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        """Generate a translation/output and report its length.

        For encoder-decoder models, `generate()`'s output does NOT include
        the source input — it starts with the decoder-start token followed
        by generated content. `generated_ids` strips that one leading token
        so `length` counts only actual generated content, matching the
        reference's `compute_seq_len` convention
        (`reference/src/base_attack.py:45-49`, which subtracts 1 unless the
        sequence is pad-first).
        """
        sequence_ids = self._model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
        generated_ids = sequence_ids[:, 1:]
        return GenerationResult(
            sequence_ids=sequence_ids,
            generated_ids=generated_ids,
            length=generated_ids.shape[-1],
        )
