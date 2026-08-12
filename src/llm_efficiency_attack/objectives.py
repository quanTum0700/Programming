"""Swappable attack objectives: differentiable losses to minimize for efficiency attacks.

Every objective has signature (logits, target_ids, adapter) -> scalar loss
and is looked up by name from config["objective"] via get_objective().
logits/target_ids come from ModelAdapter.forward_from_embeddings /
generate_and_count; an objective only ever touches the model through
adapter.eos_token_id / adapter.pad_token_id, never internals directly.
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
    """Unregistered objective name requested."""


def register_objective(name: str) -> Callable[[ObjectiveFn], ObjectiveFn]:
    """Decorator: register a loss function under `name` for lookup via config."""

    def _register(fn: ObjectiveFn) -> ObjectiveFn:
        _REGISTRY[name] = fn
        return fn

    return _register


def get_objective(name: str) -> ObjectiveFn:
    """Look up a registered objective (config["objective"]). Raises ObjectiveError, naming what's available."""
    if name not in _REGISTRY:
        raise ObjectiveError(
            f"unknown objective {name!r}; registered objectives are {sorted(_REGISTRY)!r}"
        )
    return _REGISTRY[name]


def _neutralize_pad_logit(logits: torch.Tensor, pad_token_id: int | None) -> torch.Tensor:
    # Matches reference's `s[:, self.pad_token_id] = 1e-12` exactly
    # (reference/src/base_attack.py:141) — a small POSITIVE constant, not
    # -inf (which risks NaNs colliding with other extreme logits).
    # Reproduced faithfully rather than "improved" per CLAUDE.md: never
    # invent details of the reference algorithm.
    if pad_token_id is None:
        return logits
    logits = logits.clone()
    logits[..., pad_token_id] = 1e-12
    return logits


@register_objective("leave_eos_target")
def leave_eos_target_loss(
    logits: torch.Tensor, target_ids: torch.Tensor, adapter: ModelAdapter
) -> torch.Tensor:
    """Primary objective: at every decoded step, push toward zero (via BCE) the sum of
    (a) EOS probability and (b) the probability assigned to the token the model actually
    produced there — i.e. suppress both "stop" and "confidently continue as planned".

    Faithful port of the reference's leave_eos_target_loss
    (reference/src/base_attack.py:137-153) — the loss all three executed
    NMTSloth variants actually use. Full derivation: docs/REFERENCE_NOTES.md §2.

    Known limitation, inherited not introduced: binary_cross_entropy on a
    probability very close to 0/1 can blow up. The reference's nn.BCELoss
    has the same property; not clamped here since that would be an
    undocumented deviation from the reference algorithm.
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
    # target_ids/logits are already aligned 1:1 (position i predicts
    # target_ids[i], per forward_from_embeddings' contract), so unlike the
    # reference's own seqs[i][1:] offset indexing, no shift is needed here.
    target_p = probs.gather(1, target_ids[0].unsqueeze(1)).squeeze(1)  # [tgt_len]

    pred = eos_p + target_p
    pred = pred.clone()
    pred[-1] = pred[-1] / 2  # reference does this too; no comment there explaining why (see REFERENCE_NOTES §8)

    return F.binary_cross_entropy(pred, torch.zeros_like(pred))


@register_objective("leave_eos_only")
def leave_eos_only_loss(
    logits: torch.Tensor, target_ids: torch.Tensor, adapter: ModelAdapter
) -> torch.Tensor:
    """Alternative objective: suppress EOS probability alone, no self-confidence term.

    Ported from the reference's leave_eos_loss
    (reference/src/base_attack.py:129-135) — real reference code, but dead
    there (every concrete attack class calls leave_eos_target_loss instead).
    Included as this library's required second, swappable objective
    specifically because it's reference-grounded, not invented — not as a
    recommendation. Expected weaker than leave_eos_target.
    """
    if adapter.eos_token_id is None:
        raise ValueError(
            "leave_eos_only objective requires adapter.eos_token_id; "
            "this model's config has no eos_token_id set."
        )
    if target_ids.numel() == 0:
        # target_ids is otherwise unused here, but an empty one means
        # logits has zero timesteps too — nothing to compute a loss over,
        # regardless of which objective is selected.
        raise ValueError("leave_eos_only objective requires a non-empty target_ids sequence.")

    logits = _neutralize_pad_logit(logits, adapter.pad_token_id)
    probs = F.softmax(logits, dim=-1)[0]
    eos_p = probs[:, adapter.eos_token_id]

    return F.binary_cross_entropy(eos_p, torch.zeros_like(eos_p))
