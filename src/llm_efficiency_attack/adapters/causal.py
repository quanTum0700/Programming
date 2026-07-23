"""Adapter for decoder-only (causal LM) models, e.g. GPT-2, Llama, Pythia.

The reference implementation (`reference/src/`) never supports this
architecture family — `reference/src/TranslateAPI.py` hard-codes
encoder-decoder generation internals throughout (see
`docs/REFERENCE_NOTES.md` §7, point 3). This adapter is new work, not a port
of reference code, built to satisfy the same `ModelAdapter` interface as
`Seq2SeqAdapter`.
"""

from __future__ import annotations

import torch

from .base import GenerationResult, ModelAdapter


class CausalAdapter(ModelAdapter):
    """Adapter for `AutoModelForCausalLM`-style decoder-only models."""

    def forward_from_embeddings(
        self, inputs_embeds: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        """Concatenate the perturbable prompt with the target continuation, forward once.

        Causal LMs have no separate encoder: the "prompt" and "continuation"
        live in one sequence. To teacher-force `target_ids` after a
        perturbable `inputs_embeds` prefix, the continuation's own
        embeddings are looked up (via the same embedding matrix, but without
        gradient tracking — only the prompt is being attacked) and
        concatenated after the prompt. One forward pass over the combined
        sequence gives logits for every position; the slice that predicts
        `target_ids` is `logits[:, prompt_len - 1 : prompt_len - 1 + tgt_len, :]`,
        which is standard causal-LM shift-by-one (`logits[:, i, :]` predicts
        token `i + 1`, so the last prompt position already predicts
        `target_ids[0]`). Gradients flow from the returned logits, through
        the shared forward pass, back into `inputs_embeds` — the continuation
        embeddings are along the same graph but not leaves we care about.
        """
        prompt_len = inputs_embeds.shape[1]
        target_len = target_ids.shape[1]
        with torch.no_grad():
            target_embeds = torch.nn.functional.embedding(target_ids, self.embedding_matrix())
        full_embeds = torch.cat([inputs_embeds, target_embeds], dim=1)
        outputs = self._model(inputs_embeds=full_embeds)
        return outputs.logits[:, prompt_len - 1 : prompt_len - 1 + target_len, :]

    @torch.no_grad()
    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        """Generate a continuation and report its length.

        For causal LMs, `generate()`'s output includes the prompt tokens
        verbatim followed by the newly generated ones. `generated_ids`
        strips the prompt echo (`sequence_ids[:, input_ids.shape[1]:]`) so
        `length` counts only what the model actually produced, matching
        `Seq2SeqAdapter`'s convention even though the raw `generate()` output
        shape means something different for each architecture.
        """
        sequence_ids = self._model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        generated_ids = sequence_ids[:, input_ids.shape[1] :]
        return GenerationResult(
            sequence_ids=sequence_ids,
            generated_ids=generated_ids,
            length=generated_ids.shape[-1],
        )
