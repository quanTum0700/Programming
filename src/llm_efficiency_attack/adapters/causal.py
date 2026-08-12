"""Adapter for decoder-only (causal LM) models, e.g. GPT-2, Llama, Pythia.

The reference never supports this family — reference/src/TranslateAPI.py
hard-codes encoder-decoder generation internals throughout (see
docs/REFERENCE_NOTES.md §7, point 3). New work, not a port of reference code.
"""

from __future__ import annotations

import torch

from .base import GenerationResult, ModelAdapter


class CausalAdapter(ModelAdapter):
    """Adapter for AutoModelForCausalLM-style decoder-only models."""

    def forward_from_embeddings(
        self, inputs_embeds: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        # Causal LMs have no separate encoder: prompt and continuation live
        # in one sequence. Look up the continuation's own embeddings
        # (no grad — only the prompt is being attacked) and concatenate
        # after the perturbable prompt, then forward once over the whole
        # thing.
        prompt_len = inputs_embeds.shape[1]
        target_len = target_ids.shape[1]
        with torch.no_grad():
            target_embeds = torch.nn.functional.embedding(target_ids, self.embedding_matrix())
        full_embeds = torch.cat([inputs_embeds, target_embeds], dim=1)
        outputs = self._model(inputs_embeds=full_embeds)
        # Standard causal-LM shift-by-one: logits[:, i, :] predicts token
        # i+1, so the last prompt position already predicts target_ids[0].
        # Gradients flow from these logits back through the shared forward
        # pass into inputs_embeds.
        return outputs.logits[:, prompt_len - 1 : prompt_len - 1 + target_len, :]

    @torch.no_grad()
    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        sequence_ids = self._model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        # Causal generate() output includes the prompt verbatim, followed
        # by new tokens. Strip the prompt echo so `length` counts only real
        # output — matches Seq2SeqAdapter's convention despite the raw
        # generate() output shape meaning something different per architecture.
        generated_ids = sequence_ids[:, input_ids.shape[1] :]
        return GenerationResult(
            sequence_ids=sequence_ids,
            generated_ids=generated_ids,
            length=generated_ids.shape[-1],
        )
