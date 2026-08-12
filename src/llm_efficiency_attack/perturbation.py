"""Gradient-guided perturbation search: the technical core of the attack.

Implements ONE iteration — score candidates, apply the best one (or explain
why none was applied). The outer loop (how many iterations, when to stop)
belongs to Attacker.run; matches the reference's own per-iteration structure
(reference/src/base_attack.py:188-217, MyAttack.run_attack's loop body).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import torch

from .adapters.base import ModelAdapter
from .objectives import ObjectiveFn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Candidate:
    """One shortlisted single-position substitution."""

    position: int
    token_id: int
    ids: torch.Tensor  # full candidate sequence, shape [1, seq_len]


@dataclass(frozen=True)
class IterationResult:
    """Outcome of one perturb_step call.

    ids: winning candidate's ids if applied, else unchanged.
    objective_value: differentiable loss BEFORE this iteration's mutation
    (None if it couldn't be computed — see note). cost_length: real
    generated length of `ids` (the task spec's "cost metric" log field).
    modified_positions: full set modified so far, including this iteration.
    note: explains why nothing was applied, when applied=False.
    """

    ids: torch.Tensor
    applied: bool
    objective_value: float | None
    cost_length: int
    candidates_considered: int
    modified_positions: frozenset[int]
    note: str | None = None


def _is_mps_unsupported_op_error(err: RuntimeError) -> bool:
    # PyTorch raises these as plain RuntimeErrors ("The operator
    # 'aten::...' is not currently implemented for the MPS device") with no
    # dedicated exception type, so match on message text. Loose match
    # ("implement"/"support" as substrings) since wording varies by op/version.
    msg = str(err).lower()
    return "mps" in msg and ("implement" in msg or "support" in msg)


def _compute_gradient_impl(
    adapter: ModelAdapter, ids: torch.Tensor, objective_fn: ObjectiveFn, max_new_tokens: int
) -> tuple[torch.Tensor, float, int]:
    """One attempt at the two-phase scoring pass: real no-grad generation, then a
    differentiable teacher-forced forward pass over that output. Returns
    (grad, objective_value, current_length); grad is [seq_len, hidden], one row per position.
    """
    embeds = adapter.embed(ids)
    target = adapter.generate_and_count(ids, max_new_tokens)
    logits = adapter.forward_from_embeddings(embeds, target.generated_ids)
    loss = objective_fn(logits, target.generated_ids, adapter)
    loss.backward()
    if embeds.grad is None:
        # Not observed in testing, but not provably impossible for an
        # unusual objective — fail loudly rather than treat a stale/zero
        # gradient as informative.
        raise RuntimeError(
            "gradient did not reach inputs_embeds; the objective may be "
            "constant with respect to the input for this text."
        )
    return embeds.grad[0].clone(), float(loss.item()), target.length


def _compute_gradient(
    adapter: ModelAdapter,
    ids: torch.Tensor,
    objective_fn: ObjectiveFn,
    max_new_tokens: int,
    seed: int,
) -> tuple[torch.Tensor, float, int]:
    """_compute_gradient_impl, with MPS-unsupported-op fallback (edge case required by the task spec).

    Distinct from adapters.base.resolve_device's fallback (MPS unavailable
    at all): here MPS is in use, but one specific op in the gradient path
    isn't implemented for it. On that specific failure, move model+input to
    CPU and retry once; any other RuntimeError is not swallowed.
    """
    torch.manual_seed(seed)
    try:
        return _compute_gradient_impl(adapter, ids, objective_fn, max_new_tokens)
    except RuntimeError as err:
        if adapter.device.type == "mps" and _is_mps_unsupported_op_error(err):
            warnings.warn(
                f"MPS op unsupported ({err}); falling back to CPU for this run.",
                stacklevel=2,
            )
            logger.warning("MPS op unsupported (%s); falling back to CPU", err)
            adapter.model.to("cpu")
            return _compute_gradient_impl(adapter, ids.to("cpu"), objective_fn, max_new_tokens)
        raise


def _generate_candidates(
    adapter: ModelAdapter,
    ids: torch.Tensor,
    grad: torch.Tensor,
    modified_positions: frozenset[int],
    candidates_per_position: int,
) -> list[_Candidate]:
    """HotFlip-style shortlist: every eligible position × its top-K substitutions.

    Eligible = not a special token (BOS/EOS/PAD/etc — swapping these could
    produce an invalid sequence) and not already in modified_positions
    (this is how the perturbation budget is enforced: once a position's
    used, it's permanently excluded, so `ids` can never end up differing
    from the original at more than `perturbation_budget` positions — a
    guarantee by construction, not a post-hoc check). Generalizes
    reference/src/my_attack.py:109-124 (WordAttack.token_replace_mutation)
    from per-token-id gradients to per-position ones (see adapters/base.py).

    "Input too short" edge case: naturally handled — few/no eligible
    positions just means a short/empty candidate list; perturb_step reports it via `note`.

    Why gradients on embeddings, not token ids directly: token ids are
    discrete, so there's no "x - learning_rate * gradient" step that means
    anything for them, and the loss isn't even differentiable w.r.t. them.
    Embedding VECTORS are continuous, so we differentiate w.r.t. those
    instead (HotFlip, Ebrahimi et al.) and treat the result as a first-order
    estimate of which token swap would help.
    """
    special_ids = adapter.special_token_ids
    embedding_matrix = adapter.embedding_matrix()
    seq_len = ids.shape[1]
    ids_flat = ids[0]

    candidates: list[_Candidate] = []
    with torch.no_grad():
        for pos in range(seq_len):
            if pos in modified_positions:
                continue
            token_id = int(ids_flat[pos])
            if token_id in special_ids:
                continue

            # HotFlip: first-order estimate of loss change from swapping
            # the token at this position for each vocabulary token —
            # (candidate_embedding - current_embedding) . gradient. This is
            # only a cheap linear approximation; _select_best re-scores
            # every shortlisted candidate exactly afterward.
            current_vector = embedding_matrix[token_id]
            scores = (embedding_matrix - current_vector) @ grad[pos]
            ranked = torch.argsort(scores).tolist()  # ascending: most negative = most loss-reducing

            added = 0
            for candidate_id in ranked:
                if added >= candidates_per_position:
                    break
                if candidate_id == token_id or candidate_id in special_ids:
                    continue
                new_ids = ids.clone()
                new_ids[0, pos] = candidate_id
                candidates.append(_Candidate(position=pos, token_id=candidate_id, ids=new_ids))
                added += 1

    return candidates


def _select_best(
    adapter: ModelAdapter,
    candidates: list[_Candidate],
    max_new_tokens: int,
    current_length: int,
) -> tuple[_Candidate, int] | None:
    """Exactly re-score every candidate by real generation (adapter.generate_and_count) —
    this, not the gradient, is what actually decides what gets kept.
    Returns (winner, new_length), or None if nothing strictly beats current_length
    (the "no candidate improves" edge case).

    Keeps the FIRST strict improvement (matches numpy.argmax's
    first-occurrence tie-break, same as the reference's select_best /
    pred_len.argmax() at reference/src/base_attack.py:174) — candidates are
    generated in a fixed order, so this stays deterministic under a fixed seed.

    Deliberately stricter than the reference: the reference always moves to
    the argmax candidate even when it isn't an improvement (tracking a
    separate "best ever seen" text); here a non-improving candidate is
    simply never applied, so `ids`'s real length never decreases across applied iterations.
    """
    best: tuple[_Candidate, int] | None = None
    best_length = current_length
    for candidate in candidates:
        result = adapter.generate_and_count(candidate.ids, max_new_tokens)
        if result.length > best_length:
            best_length = result.length
            best = (candidate, result.length)
    return best


# This module works entirely in token-id space across iterations — never
# decoding to text and re-tokenizing mid-search. That's what makes
# `modified_positions` (a set of plain integer indices) valid to track
# across iterations at all: every substitution replaces one token with one
# token, so sequence length — and position indices — never changes. The
# reference re-tokenizes a STRING every iteration
# (reference/src/base_attack.py:179, current_adv_text: List[str]), which
# exposes it to subword tokenizers not being perfectly invertible under
# decode-then-encode. Staying in id-space avoids that failure mode; text is
# produced only once, at the very end, by Attacker.run.


def perturb_step(
    adapter: ModelAdapter,
    ids: torch.Tensor,
    objective_fn: ObjectiveFn,
    modified_positions: frozenset[int],
    perturbation_budget: int,
    max_new_tokens: int,
    candidates_per_position: int,
    seed: int,
) -> IterationResult:
    """Run one search iteration: compute gradient -> shortlist candidates -> exactly
    re-score -> apply the winner, or return applied=False with a `note`
    explaining why (budget exhausted, no eligible positions, no improving
    candidate, missing EOS token, MPS-unsupported op — all required edge
    cases degrade gracefully here rather than raising).
    """
    if len(modified_positions) >= perturbation_budget:
        current = adapter.generate_and_count(ids, max_new_tokens)
        return IterationResult(
            ids=ids,
            applied=False,
            objective_value=None,
            cost_length=current.length,
            candidates_considered=0,
            modified_positions=modified_positions,
            note="perturbation budget exhausted; no further positions may be modified",
        )

    try:
        grad, objective_value, current_length = _compute_gradient(
            adapter, ids, objective_fn, max_new_tokens, seed
        )
    except ValueError as err:
        # e.g. the selected objective requires adapter.eos_token_id and this model has none.
        current = adapter.generate_and_count(ids, max_new_tokens)
        logger.warning("objective computation failed, skipping iteration: %s", err)
        return IterationResult(
            ids=ids,
            applied=False,
            objective_value=None,
            cost_length=current.length,
            candidates_considered=0,
            modified_positions=modified_positions,
            note=f"objective computation failed: {err}",
        )

    candidates = _generate_candidates(
        adapter, ids, grad, modified_positions, candidates_per_position
    )
    if not candidates:
        return IterationResult(
            ids=ids,
            applied=False,
            objective_value=objective_value,
            cost_length=current_length,
            candidates_considered=0,
            modified_positions=modified_positions,
            note="no eligible substitution positions (input too short, or all "
            "non-special positions already modified)",
        )

    best = _select_best(adapter, candidates, max_new_tokens, current_length)
    if best is None:
        return IterationResult(
            ids=ids,
            applied=False,
            objective_value=objective_value,
            cost_length=current_length,
            candidates_considered=len(candidates),
            modified_positions=modified_positions,
            note="no candidate improved real generated length over the current text",
        )

    winning_candidate, new_length = best
    return IterationResult(
        ids=winning_candidate.ids,
        applied=True,
        objective_value=objective_value,
        cost_length=new_length,
        candidates_considered=len(candidates),
        modified_positions=modified_positions | {winning_candidate.position},
        note=None,
    )
