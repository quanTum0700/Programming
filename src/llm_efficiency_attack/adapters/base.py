"""Abstract model adapter: the ONLY interface the attack core is allowed to use.

Absorbs every model-specific assumption from docs/REFERENCE_NOTES.md §7
(embedding access, EOS/pad ids, encoder-decoder-vs-causal generation,
tokenizer special tokens). Nothing outside adapters/ may import torch.nn,
inspect model.config, or call model.generate()/forward() directly — a new
capability goes on this interface, implemented per architecture.
"""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    """Resolve "cpu"/"mps" to a torch.device, falling back to CPU (with a warning) if MPS is unavailable."""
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
    """Result of one real (no-gradient) generation call.

    sequence_ids: raw model.generate() output (includes the prompt for
    causal LMs, not for seq2seq). generated_ids: just the new content,
    prompt echo / decoder-start token already stripped, so callers get a
    consistent "what did the model produce" tensor either way. length:
    generated_ids.shape[-1] — the cost-metric primitive.
    """

    sequence_ids: torch.Tensor
    generated_ids: torch.Tensor
    length: int


class ModelAdapter(ABC):
    """Everything else (encode/decode/embed/special tokens) is identical across HF architectures and
    lives here; only `forward_from_embeddings` and `generate_and_count` are genuinely
    architecture-specific, so those are the two abstract methods subclasses implement.
    """

    def __init__(self, model: torch.nn.Module, tokenizer: object, device: str) -> None:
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

        # This attack only ever needs to READ gradients (into a standalone
        # `embed()` leaf tensor), never to update the model. Model params
        # require_grad=True by default; left alone, every backward() call
        # would also accumulate .grad on every transformer weight (wasted
        # memory, and unboundedly growing since PyTorch accumulates rather
        # than overwrites). Freezing once here removes that failure mode
        # instead of relying on callers to zero_grad() every iteration.
        for param in self._model.parameters():
            param.requires_grad_(False)

    def to(self, device: str) -> None:
        """Move the wrapped model to a (possibly new) device, in place.

        Exists because `Attacker(model)` has no `device` arg — only
        `run(x, config)` knows the target device — so `attacker.py`
        retargets via this method instead of poking `_device`/`_model` directly.
        """
        self._device = resolve_device(device)
        self._model = self._model.to(self._device)

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    @property
    def tokenizer(self) -> object:
        return self._tokenizer

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def eos_token_id(self) -> int | None:
        eos = self._model.config.eos_token_id
        # Some HF configs expose a list of eos ids; the reference assumes a
        # single id and so do we — take the first, logged since it's a
        # silent narrowing.
        if isinstance(eos, (list, tuple)):
            logger.debug("model exposes multiple eos_token_id values %r, using the first", eos)
            return eos[0] if eos else None
        return eos

    @property
    def pad_token_id(self) -> int | None:
        return self._model.config.pad_token_id

    @property
    def special_token_ids(self) -> frozenset[int]:
        """Token ids that must never be produced as substitution candidates."""
        return frozenset(self._tokenizer.all_special_ids)

    def embedding_matrix(self) -> torch.nn.Parameter:
        """Shape [vocab_size, hidden]."""
        return self._model.get_input_embeddings().weight

    def encode(self, text: str) -> torch.Tensor:
        """Tokenize to an id tensor of shape [1, seq_len] on this adapter's device."""
        return self._tokenizer(text, return_tensors="pt").input_ids.to(self._device)

    def decode(self, ids: torch.Tensor) -> str:
        """Decode ids back to text, dropping special tokens."""
        if ids.dim() == 2:
            ids = ids[0]
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up embeddings for input_ids as a fresh, gradient-tracked leaf tensor, shape [1, seq_len, hidden]."""
        # A dedicated input tensor, rather than the reference's approach of
        # reading .grad off the shared embedding parameter after a plain
        # forward(input_ids=...) call (reference/src/base_attack.py:22,202).
        # That approach yields gradient aggregated PER TOKEN ID — summed
        # across every position the token occupies, since nn.Embedding's
        # backward sums repeated-index contributions — so a repeated word's
        # occurrences become indistinguishable. On a tied-embedding model it
        # is also contaminated: measured on t5-small, whose encoder, decoder
        # and lm_head share one matrix, only ~31% of the gradient magnitude
        # on the sentence's rows comes from the encoder input path. This
        # tensor gives one clean gradient vector PER POSITION, which is what
        # candidate scoring in perturbation.py indexes (grad[pos]).
        #
        # No .detach()/.clone() here: __init__ froze every model parameter,
        # so this output is already a non-grad-tracking leaf and both calls
        # were verified to be exact no-ops (bit-identical embeds.grad on
        # t5-small and tiny-random-gpt2). This does couple embed() to that
        # freeze — unfreeze the model and embeds.grad goes None, which
        # perturbation.py:74 turns into a loud RuntimeError rather than a
        # silent wrong answer.
        weight = self.embedding_matrix()
        embeds = torch.nn.functional.embedding(input_ids, weight)
        embeds.requires_grad_(True)
        return embeds

    @abstractmethod
    def forward_from_embeddings(
        self, inputs_embeds: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable forward pass: score target_ids given a perturbable prefix.

        inputs_embeds: [1, src_len, hidden], from embed(). target_ids: the
        sequence to teacher-force and score, [1, tgt_len] — in practice
        generate_and_count's real output on the same input, run first
        under no-grad. Returns logits [1, tgt_len, vocab_size] aligned 1:1
        with target_ids: position i is the model's predicted distribution
        for target_ids[..., i].

        This is the one place gradients can flow back to inputs_embeds.
        Why a single teacher-forced forward pass rather than a
        differentiable re-implementation of generate() (which is what the
        reference's TranslateAPI.py does, backprop-ing through its own
        beam-search copy): in transformers==4.44.2,
        `GenerationMixin.generate` is `@torch.no_grad()`-decorated (checked
        by reading its source), so gradients cannot flow through it, and
        reimplementing beam search generically for both architectures is
        out of scope here. Instead: run real no-grad generate() once, then
        ONE differentiable forward pass teacher-forcing that same output.
        Trades "gradient through the literal decode" for "gradient through
        a forward pass reproducing its outputs" — a real simplification,
        not a hidden one.
        """

    @abstractmethod
    def generate_and_count(self, input_ids: torch.Tensor, max_new_tokens: int) -> GenerationResult:
        """Run real (no-gradient) generation; the cost-metric primitive metrics.py builds on.

        input_ids: [1, seq_len], from encode(). max_new_tokens: hard cap
        passed to model.generate(). Returns a GenerationResult with the
        prompt echo (causal) or decoder-start token (seq2seq) already
        stripped from generated_ids, so `length` means "new content
        produced" consistently across architectures.
        """
