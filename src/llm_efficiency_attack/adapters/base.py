"""Abstract model adapter: the ONLY interface the attack core is allowed to use.

Every model-specific assumption identified in ``docs/REFERENCE_NOTES.md`` §7
(embedding matrix access, EOS/pad token ids, encoder-decoder-vs-causal
generation internals, the tokenizer's special-token API) is absorbed here.
Nothing outside `adapters/` may import `torch.nn`, inspect `model.config`, or
call `model.generate()` / `model.forward()` directly — if a later stage needs
a new capability from the model, it is added as a method on this interface,
implemented per architecture, not special-cased in the core attack loop.

Design decisions worth flagging to a reviewer up front:

1. **Why an explicit "forward from embeddings" method, and not just reusing
   the reference's approach of reading `.grad` off the shared embedding
   parameter after a normal `forward(input_ids=...)` call:** that *does*
   work (the reference does exactly this — `src/base_attack.py:22,202` in
   the cloned reference repo) but only gives you gradient aggregated *per
   token id*, summed across every position that token happens to occupy in
   the sentence (`nn.Embedding`'s backward sums contributions from repeated
   indices). If a word appears twice, you cannot tell the two occurrences'
   gradients apart. Passing a dedicated `inputs_embeds` leaf tensor gives a
   gradient of shape `[seq_len, hidden]` — one vector *per position* — which
   is strictly more informative and is what Stage 6's candidate scoring
   needs. This is a deliberate improvement over the reference, not an
   oversight; flagged per the working agreement's "flag discrepancies,
   don't silently reconcile" rule.

2. **Why a single teacher-forced forward pass, not a differentiable
   re-implementation of `generate()`:** the reference's `translate()`
   (`reference/src/TranslateAPI.py`) is a hand-modified copy of an old
   `transformers` internal `generate()` that deliberately avoids
   `torch.no_grad()`, so it can backprop through the full beam-search decode.
   In the `transformers==4.44.2` version pinned for this project,
   `GenerationMixin.generate` is decorated `@torch.no_grad()` (verified by
   inspecting its source), so gradients cannot flow through it, and
   reimplementing beam search generically across both architectures is out
   of scope for a job-application-sized deliverable. Instead: run the real,
   no-grad `generate()` once to get the model's actual output sequence, then
   do ONE differentiable forward pass that teacher-forces that same sequence
   and reads off per-step logits. This trades "gradient through the literal
   decoding process" for "gradient through a forward pass reproducing that
   process's outputs" — a real simplification versus the reference, and the
   reason Stage 6 must document it again when it explains the loss.
"""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    """Resolve a requested device string, falling back to CPU when needed.

    Args:
        requested: ``"cpu"`` or ``"mps"`` (already validated by
            :func:`llm_efficiency_attack.config.validate_config`).

    Returns:
        A ``torch.device``. Falls back to CPU with a logged warning if
        ``"mps"`` was requested but is not available on this machine — per
        the hard requirement in ``CLAUDE.md`` that MPS unavailability must
        never crash the run.
    """
    if requested == "mps" and not torch.backends.mps.is_available():
        warnings.warn(
            "device='mps' was requested but MPS is not available on this "
            "machine; falling back to CPU.",
            stacklevel=2,
        )
        logger.warning("MPS requested but unavailable, falling back to CPU")
        return torch.device("cpu")
    return torch.device(requested)


@dataclass(frozen=True)
class GenerationResult:
    """Result of a real (no-gradient) generation call.

    Attributes:
        sequence_ids: The full output tensor as returned by
            ``model.generate()``, shape ``[1, seq_len]``. For causal LMs
            this includes the prompt tokens; for seq2seq it does not — see
            each adapter's ``generate_and_count`` docstring.
        generated_ids: Just the newly generated content, with the prompt
            echo (causal LMs) and the leading decoder-start token (seq2seq)
            stripped, so callers get a consistent "what did the model
            actually produce" tensor regardless of architecture.
        length: ``generated_ids.shape[-1]`` — the cost-metric primitive.
    """

    sequence_ids: torch.Tensor
    generated_ids: torch.Tensor
    length: int


class ModelAdapter(ABC):
    """Abstract interface absorbing every model/tokenizer-specific detail.

    Concrete subclasses (:class:`~llm_efficiency_attack.adapters.seq2seq.Seq2SeqAdapter`,
    :class:`~llm_efficiency_attack.adapters.causal.CausalAdapter`) implement
    the two abstract methods, ``forward_from_embeddings`` and
    ``generate_and_count``, because those are the two places where seq2seq
    (encoder-decoder) and causal (decoder-only) generation genuinely differ.
    Everything else (embedding lookup, tokenizer access, special-token ids)
    is identical across HF architectures and is implemented once, here.
    """

    def __init__(self, model: torch.nn.Module, tokenizer: object, device: str) -> None:
        """Wrap a Hugging Face model + tokenizer pair.

        Args:
            model: A loaded `transformers.PreTrainedModel`.
            tokenizer: Its matching `transformers.PreTrainedTokenizerBase`.
            device: ``"cpu"`` or ``"mps"``; resolved via :func:`resolve_device`.

        Raises:
            ValueError: If the model exposes no input embedding matrix —
                the attack has no gradient surface to work with without one.
        """
        self._device = resolve_device(device)
        self._model = model.to(self._device)
        self._model.eval()  # disable dropout: required for determinism given a fixed seed
        self._tokenizer = tokenizer

        embeddings = self._model.get_input_embeddings()
        if embeddings is None:
            raise ValueError(
                f"model {type(model).__name__} has no input embedding matrix "
                "(get_input_embeddings() returned None); this attack requires "
                "one as the gradient surface for candidate scoring."
            )

        # This is a white-box attack that only ever needs to READ gradients
        # (into a standalone `inputs_embeds` leaf tensor via `embed()`), never
        # to update the model. Model parameters have `requires_grad=True` by
        # default from `from_pretrained`; left alone, every `backward()` call
        # in the perturbation search would also populate `.grad` on every
        # transformer weight (wasted memory and compute, and — since PyTorch
        # accumulates rather than overwrites gradients — it would keep
        # growing across iterations unless something remembered to call
        # `model.zero_grad()` every time). Freezing once here is simpler and
        # removes the failure mode entirely rather than relying on every
        # caller remembering to zero grads.
        for param in self._model.parameters():
            param.requires_grad_(False)

    def to(self, device: str) -> None:
        """Move the wrapped model to a (possibly new) device, in place.

        Exists because the required public API is `Attacker(model)` — no
        `device` argument — so `Attacker.__init__` cannot know the target
        device; only `Attacker.run(x, config)` does, once `config` arrives.
        Rather than have `attacker.py` reach into `ModelAdapter`'s private
        `_device`/`_model` state directly (which would break the "only the
        adapter touches model internals" boundary this layer exists to
        enforce), the adapter exposes this one method to retarget itself.

        Args:
            device: ``"cpu"`` or ``"mps"``, resolved via :func:`resolve_device`
                (so an unavailable MPS request still falls back to CPU with
                a warning here, exactly as at construction time).
        """
        self._device = resolve_device(device)
        self._model = self._model.to(self._device)

    @property
    def model(self) -> torch.nn.Module:
        """The wrapped Hugging Face model."""
        return self._model

    @property
    def tokenizer(self) -> object:
        """The wrapped tokenizer."""
        return self._tokenizer

    @property
    def device(self) -> torch.device:
        """The resolved compute device (never ``"mps"`` if unavailable)."""
        return self._device

    @property
    def eos_token_id(self) -> int | None:
        """The model's end-of-sequence token id, or ``None`` if it has none.

        Some HF configs expose a list of eos ids (multiple valid stop
        tokens); the reference implementation assumes a single id, and so
        do we — the first entry is used, logged at debug level so this
        silent narrowing is at least traceable.
        """
        eos = self._model.config.eos_token_id
        if isinstance(eos, (list, tuple)):
            logger.debug("model exposes multiple eos_token_id values %r, using the first", eos)
            return eos[0] if eos else None
        return eos

    @property
    def pad_token_id(self) -> int | None:
        """The model's pad token id, or ``None`` if it has none."""
        return self._model.config.pad_token_id

    @property
    def special_token_ids(self) -> frozenset[int]:
        """Token ids that must never be produced as substitution candidates."""
        return frozenset(self._tokenizer.all_special_ids)

    def embedding_matrix(self) -> torch.nn.Parameter:
        """The model's input embedding weight matrix, shape ``[vocab_size, hidden]``."""
        return self._model.get_input_embeddings().weight

    def encode(self, text: str) -> torch.Tensor:
        """Tokenize text into an input id tensor of shape ``[1, seq_len]`` on this adapter's device."""
        return self._tokenizer(text, return_tensors="pt").input_ids.to(self._device)

    def decode(self, ids: torch.Tensor) -> str:
        """Decode a 1-D or ``[1, seq_len]`` id tensor back to text, dropping special tokens."""
        if ids.dim() == 2:
            ids = ids[0]
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up embeddings for ``input_ids`` as a fresh, gradient-tracked leaf tensor.

        Deliberately detached and cloned from the embedding matrix (see the
        module docstring, point 1): the returned tensor's ``.grad`` after a
        later ``backward()`` gives one gradient vector per *position* in
        ``input_ids``, not one per vocabulary row.

        Args:
            input_ids: Shape ``[1, seq_len]``.

        Returns:
            A leaf tensor of shape ``[1, seq_len, hidden]`` with
            ``requires_grad=True``.
        """
        weight = self.embedding_matrix()
        embeds = torch.nn.functional.embedding(input_ids, weight).detach().clone()
        embeds.requires_grad_(True)
        return embeds

    @abstractmethod
    def forward_from_embeddings(
        self, inputs_embeds: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable forward pass: score ``target_ids`` given a perturbable prefix.

        This is the "forward pass that accepts embeddings directly" the
        adapter interface exists to provide — it is the only place gradients
        can flow back to ``inputs_embeds`` (and, from there, tell us how
        substituting a token at a given position would change the loss;
        see :meth:`embed`).

        Args:
            inputs_embeds: The perturbable input's embeddings, shape
                ``[1, src_len, hidden]``, typically produced by :meth:`embed`.
            target_ids: The sequence to teacher-force and score against,
                shape ``[1, tgt_len]`` — in practice the real output of
                :meth:`generate_and_count` on the same input, run first
                under no-grad. Not itself perturbed or gradient-tracked.

        Returns:
            Per-step logits aligned 1:1 with ``target_ids``, shape
            ``[1, tgt_len, vocab_size]``: position ``i`` is the model's
            predicted distribution for ``target_ids[..., i]``.
        """

    @abstractmethod
    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        """Run real (no-gradient) generation and report its length.

        This is the cost-metric primitive: :mod:`llm_efficiency_attack.metrics`
        (Stage 4) builds the before/after comparison on top of the ``length``
        field this returns.

        Args:
            input_ids: Shape ``[1, seq_len]``, from :meth:`encode`.
            max_new_tokens: Passed through to ``model.generate()`` as a hard
                cap, so a successful attack cannot make a test hang.

        Returns:
            A :class:`GenerationResult` with the prompt echo (causal LMs) or
            leading decoder-start token (seq2seq) already stripped from
            ``generated_ids``, so ``length`` means "how much new content did
            the model produce" consistently across architectures.
        """
