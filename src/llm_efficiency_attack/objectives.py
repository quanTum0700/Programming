"""Swappable attack objectives: differentiable losses to minimize for efficiency attacks.

Every objective here has the same signature — ``(logits, target_ids, adapter)
-> scalar loss`` — and is looked up by name from ``config["objective"]`` via
:func:`get_objective`, satisfying the task spec's requirement that the
attack objective be swappable. ``logits``/``target_ids`` come from
:meth:`~llm_efficiency_attack.adapters.base.ModelAdapter.forward_from_embeddings`
and :meth:`~llm_efficiency_attack.adapters.base.ModelAdapter.generate_and_count`
respectively (Stage 6 wires this up); an objective only ever touches the
model through ``adapter.eos_token_id`` / ``adapter.pad_token_id``, never
model internals directly.
"""

from __future__ import annotations

import logging
from typing import Callable

import torch
import torch.nn.functional as F

from .adapters.base import ModelAdapter

logger = logging.getLogger(__name__)

ObjectiveFn = Callable[[torch.Tensor, torch.Tensor, ModelAdapter], torch.Tensor]

_REGISTRY: dict[str, ObjectiveFn] = {}


class ObjectiveError(ValueError):
    """Raised when an unregistered objective name is requested."""


def register_objective(name: str) -> Callable[[ObjectiveFn], ObjectiveFn]:
    """Decorator: register a loss function under ``name`` for lookup via config."""

    def _register(fn: ObjectiveFn) -> ObjectiveFn:
        _REGISTRY[name] = fn
        return fn

    return _register


def get_objective(name: str) -> ObjectiveFn:
    """Look up a registered objective by name.

    Args:
        name: The value of ``config["objective"]``.

    Returns:
        The objective function, callable as ``fn(logits, target_ids, adapter)``.

    Raises:
        ObjectiveError: If ``name`` is not registered. Names the offending
            value and lists what is available, matching the config
            validation error style elsewhere in this library.
    """
    if name not in _REGISTRY:
        raise ObjectiveError(
            f"unknown objective {name!r}; registered objectives are {sorted(_REGISTRY)!r}"
        )
    return _REGISTRY[name]


def _neutralize_pad_logit(logits: torch.Tensor, pad_token_id: int | None) -> torch.Tensor:
    """Set the pad-token logit to a small constant before softmax, if the model has one.

    Matches the reference's `s[:, self.pad_token_id] = 1e-12`
    (`reference/src/base_attack.py:141`) exactly: a small *positive* constant,
    not `-inf`. The reference doesn't comment on why, but `-inf` risks
    NaNs if it ever collides with other numerically extreme logits; `1e-12`
    achieves "softmax assigns this next to no probability" without that
    risk. Faithfully reproduced rather than "improved", per the working
    agreement (`CLAUDE.md`: never invent details of NMTSloth's algorithm).
    """
    if pad_token_id is None:
        return logits
    logits = logits.clone()
    logits[..., pad_token_id] = 1e-12
    return logits


@register_objective("leave_eos_target")
def leave_eos_target_loss(
    logits: torch.Tensor, target_ids: torch.Tensor, adapter: ModelAdapter
) -> torch.Tensor:
    """Primary objective: suppress EOS probability and the model's confidence in its own output.

    Faithful generalization of the reference's `leave_eos_target_loss`
    (`reference/src/base_attack.py:137-153`) — the loss actually used by all
    three executed NMTSloth attack variants (`CharacterAttack`, `WordAttack`,
    `StructureAttack` in `reference/src/my_attack.py`). See
    `docs/REFERENCE_NOTES.md` §2 for the full derivation; in short: at every
    decoded step, this pushes toward zero the *sum* of (a) the probability
    assigned to the EOS token and (b) the probability assigned to whatever
    token the model actually produced at that step (its own confidence in
    its greedy choice) — via binary cross-entropy against an all-zero
    target. Minimizing this makes the model less and less sure it should
    stop or continue confidently down its current path, empirically
    lengthening generation. The reference halves the last timestep's value
    (`pred[-1] = pred[-1] / 2`); the reference has no comment explaining why,
    and neither could I determine it from the code alone (see
    `docs/REFERENCE_NOTES.md` §8, "Open questions") — reproduced as-is.

    The index alignment differs from the reference by construction, not by
    choice: the reference indexes `seqs[i][1:]` (its own decoded sequence,
    offset by one) against `scores` from a custom beam-search
    reimplementation. Here, `target_ids` and `logits` are already aligned
    1:1 by `ModelAdapter.forward_from_embeddings`'s contract (position `i`
    of `logits` predicts `target_ids[i]`), so no offset is needed — see
    `adapters/base.py`'s module docstring for why that contract exists.

    Args:
        logits: Shape ``[1, tgt_len, vocab_size]``, from
            `adapter.forward_from_embeddings(...)`.
        target_ids: Shape ``[1, tgt_len]``, the sequence being teacher-forced
            (in practice, the model's own real greedy output).
        adapter: Used only for `adapter.eos_token_id` / `adapter.pad_token_id`.

    Returns:
        A scalar loss tensor, differentiable back to whatever produced
        ``logits`` (i.e. the `inputs_embeds` passed into
        `forward_from_embeddings`).

    Raises:
        ValueError: If `adapter.eos_token_id` is `None` (this objective is
            undefined without an EOS concept to suppress) or if
            `target_ids` is empty (nothing to compute a loss over).

    Known numerical limitation (inherited from the reference, not
    introduced here): `binary_cross_entropy` on a probability very close to
    0 or 1 can produce a very large or infinite loss. The reference has the
    same property (`nn.BCELoss` is the same formula). Untrained/small test
    models rarely produce probabilities that extreme, but a confident,
    fully-trained model in principle could — flagged here rather than
    silently clamped, since clamping would be an undocumented deviation
    from the reference algorithm.
    """
    if adapter.eos_token_id is None:
        raise ValueError(
            "leave_eos_target objective requires adapter.eos_token_id; "
            "this model's config has no eos_token_id set."
        )
    if target_ids.numel() == 0:
        raise ValueError("leave_eos_target objective requires a non-empty target_ids sequence.")

    logits = _neutralize_pad_logit(logits, adapter.pad_token_id)
    probs = F.softmax(logits, dim=-1)[0]  # [tgt_len, vocab_size]

    eos_p = probs[:, adapter.eos_token_id]  # [tgt_len]
    target_p = probs.gather(1, target_ids[0].unsqueeze(1)).squeeze(1)  # [tgt_len]

    pred = eos_p + target_p
    pred = pred.clone()
    pred[-1] = pred[-1] / 2

    return F.binary_cross_entropy(pred, torch.zeros_like(pred))


@register_objective("leave_eos_only")
def leave_eos_only_loss(
    logits: torch.Tensor, target_ids: torch.Tensor, adapter: ModelAdapter
) -> torch.Tensor:
    """Alternative objective: suppress EOS probability only, no self-confidence term.

    Ported from the reference's `leave_eos_loss`
    (`reference/src/base_attack.py:129-135`) — present in the reference
    source but never actually called: every concrete attack class's
    `compute_loss` calls `leave_eos_target_loss` instead, with the
    `leave_eos_loss` call commented out (e.g.
    `reference/src/my_attack.py:36-37`). It is dead code in the reference,
    included here as this library's required second, swappable objective
    (task spec: "the attack objective must be swappable") specifically
    *because* it's a real, reference-grounded alternative rather than an
    invented one — not because the reference recommends it. Expected to be
    a weaker signal than `leave_eos_target` since it drops the
    self-confidence-suppression term.

    Args:
        logits: Shape ``[1, tgt_len, vocab_size]``.
        target_ids: Shape ``[1, tgt_len]``. Unused by this objective (kept
            in the signature so every registered objective is
            interchangeable without the caller needing to know which one
            needs it) — accepted but ignored, which is why it's still
            required to be non-empty: an empty `target_ids` means `logits`
            has zero timesteps too, and there is nothing to compute a loss
            over regardless of which objective is selected.
        adapter: Used only for `adapter.eos_token_id` / `adapter.pad_token_id`.

    Returns:
        A scalar loss tensor.

    Raises:
        ValueError: If `adapter.eos_token_id` is `None`, or `target_ids` is empty.
    """
    if adapter.eos_token_id is None:
        raise ValueError(
            "leave_eos_only objective requires adapter.eos_token_id; "
            "this model's config has no eos_token_id set."
        )
    if target_ids.numel() == 0:
        raise ValueError("leave_eos_only objective requires a non-empty target_ids sequence.")

    logits = _neutralize_pad_logit(logits, adapter.pad_token_id)
    probs = F.softmax(logits, dim=-1)[0]
    eos_p = probs[:, adapter.eos_token_id]

    return F.binary_cross_entropy(eos_p, torch.zeros_like(eos_p))
