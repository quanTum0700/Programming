"""Gradient-guided perturbation search: the technical core of the attack.

This module implements ONE iteration of the search — "given the current
text and a budget of positions still available to change, find the single
best substitution and apply it, or explain why none was applied." The outer
loop (how many iterations to run, when to stop) belongs to
:meth:`~llm_efficiency_attack.attacker.Attacker.run` (Stage 7); keeping that
split means this file can be tested and reasoned about as one self-contained
step, matching the reference's own per-iteration structure
(`reference/src/base_attack.py:188-217`, `MyAttack.run_attack`'s loop body).

**Why embedding-space gradients, not direct optimization on token ids:**
token ids are discrete (integer indices into a vocabulary); there is no
`x - learning_rate * gradient` step that means anything for them, and the
loss is not even differentiable with respect to them in the first place —
only the *embedding vectors* the ids map to are continuous and
differentiable. The standard trick (HotFlip, Ebrahimi et al.; the reference
implementation's approach too) is: compute the gradient of the loss with
respect to the embedding vector actually used at each input position, then
use that gradient as a first-order (linear) estimate of how loss would
change if a *different* token — with a different embedding vector — had
been looked up instead. It's an approximation (a local linearization), which
is exactly why every candidate this produces is re-scored *exactly*
afterward (§ candidate selection below) rather than trusted outright.

**How candidates are scored:** two-phase, matching
`reference/src/my_attack.py:109-124` (`WordAttack.token_replace_mutation`)
generalized to arbitrary architectures via the adapter interface:

1. **Cheap shortlist (approximate, gradient-based).** For every eligible
   position, for every vocabulary token, compute the first-order dot-product
   estimate `(candidate_embedding − current_embedding) · gradient` and keep
   the most promising `config["candidates_per_position"]` substitutions per
   position. The reference's equivalent cap is a hard-coded `50`
   (`reference/src/my_attack.py:122`); here it comes from config instead,
   per the task spec's "nothing hard-coded" hyperparameter requirement, with
   a smaller default (`10`) since exact re-scoring means one real
   `model.generate()` call per candidate — see `config.py`'s field doc for
   the measured reason (50/position was impractically slow on CPU against a
   real, non-tiny-test model; see `docs/PROGRESS.md`, Stage 8).
2. **Exact re-scoring (real, no gradient).** Run real, no-grad generation
   (`adapter.generate_and_count`) on every shortlisted candidate and keep
   only the single one with the greatest real generated length — exactly the
   reference's `select_best` (`reference/src/base_attack.py:155-174`,
   `pred_len.argmax()`). This is what actually decides what gets kept; the
   gradient in step 1 only narrows the search space cheaply.

**How the perturbation budget is enforced:** `config["perturbation_budget"]`
is documented (`config.py`) as "maximum number of tokens that may be
modified in adv_x" — a hard cap on how many *positions* may ever differ from
the original input, not (as in the reference) a cap on iteration count. This
module tracks the exact set of positions already modified and refuses to
consider any new position once that set reaches the budget — so `adv_x`
provably never exceeds it by construction, not by post-hoc checking. This is
possible cleanly because every substitution here replaces one token with
one token at a fixed position (never inserting or deleting), so a sentence's
tokenized length — and therefore its position indices — never changes
across iterations. This also means this module works entirely in
token-id space, converting to text only once, at the very end of the whole
attack (`Attacker.run`, Stage 7) — unlike the reference, which re-tokenizes
a *string* every iteration (`reference/src/base_attack.py:179`,
`current_adv_text: List[str]`) and so is exposed to subword tokenizers not
being perfectly invertible under decode-then-encode. Staying in id-space
avoids that failure mode entirely; a deliberate improvement, not an
oversight.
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
    """Outcome of one call to :func:`perturb_step`.

    Attributes:
        ids: The resulting token ids — the winning candidate's ids if
            ``applied`` is ``True``, otherwise unchanged from the input.
        applied: Whether a substitution was actually made this iteration.
        objective_value: The differentiable loss computed on the input
            *before* this iteration's mutation, or ``None`` if it couldn't
            be computed (see ``note``). This is the "per-iteration objective
            value" the task spec's `logs` requires.
        cost_length: The real generated length (via
            `adapter.generate_and_count`) of ``ids`` — of the new text if
            applied, otherwise of the unchanged input. The "cost metric"
            `logs` field.
        candidates_considered: How many shortlisted candidates were
            exactly re-scored this iteration (0 if the search short-circuited).
        modified_positions: The full set of positions modified so far,
            including this iteration's change if any — threaded through so
            the caller (Stage 7's outer loop) doesn't need to recompute it.
        note: ``None`` on a normal successful application; otherwise a
            human-readable explanation of why nothing was applied, covering
            the edge cases this module is required to degrade gracefully on
            (budget exhausted, no eligible positions, no improving
            candidate, objective computation failed).
    """

    ids: torch.Tensor
    applied: bool
    objective_value: float | None
    cost_length: int
    candidates_considered: int
    modified_positions: frozenset[int]
    note: str | None = None


def _is_mps_unsupported_op_error(err: RuntimeError) -> bool:
    """Heuristically identify PyTorch's "op not implemented for MPS" errors.

    PyTorch raises these as plain `RuntimeError`s with messages like
    "The operator 'aten::...' is not currently implemented for the MPS
    device" — there is no dedicated exception type to catch, so this
    matches on the message text. Deliberately loose ("implement" / "support"
    as substrings, not the exact phrase "not implemented") since PyTorch's
    wording varies by op and version (e.g. "not currently implemented" has
    an extra word an exact-phrase match would miss).
    """
    msg = str(err).lower()
    return "mps" in msg and ("implement" in msg or "support" in msg)


def _compute_gradient_impl(
    adapter: ModelAdapter, ids: torch.Tensor, objective_fn: ObjectiveFn, max_new_tokens: int
) -> tuple[torch.Tensor, float, int]:
    """One attempt at the two-phase differentiable scoring pass (see module docstring).

    Returns:
        ``(grad, objective_value, current_length)`` where ``grad`` has shape
        ``[seq_len, hidden]`` (one row per input position).

    Raises:
        ValueError: Propagated from ``objective_fn`` — e.g. the model has no
            EOS token and the selected objective requires one.
        RuntimeError: Propagated from PyTorch, notably MPS-unsupported-op
            errors, which the caller (:func:`_compute_gradient`) may retry on CPU.
    """
    embeds = adapter.embed(ids)
    target = adapter.generate_and_count(ids, max_new_tokens)
    logits = adapter.forward_from_embeddings(embeds, target.generated_ids)
    loss = objective_fn(logits, target.generated_ids, adapter)
    loss.backward()
    if embeds.grad is None:
        # Not observed in testing, but not provably impossible for an
        # unusual objective — fail loudly rather than let a caller silently
        # treat a stale/zero gradient as informative.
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
    """Compute the per-position embedding gradient, with MPS-unsupported-op fallback.

    Edge case: "an op is unsupported on MPS -> fall back to CPU with a
    warning" (required by `docs/claude_code_plan.md` Stage 6). This is
    distinct from `adapters.base.resolve_device`'s fallback (which handles
    MPS being unavailable *at all*): here, MPS is available and in use, but
    a *specific* op in the gradient path (gradient ops are the usual
    offenders, per `CLAUDE.md`) isn't implemented for it. On that specific
    failure, the model and input are moved to CPU and the attempt is
    retried once; any other `RuntimeError` is not swallowed.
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
    """HotFlip-style candidate shortlist: every eligible position × its top-K substitutions.

    Eligible positions exclude special tokens (BOS/EOS/PAD/etc. — swapping
    these could produce an invalid or meaningless sequence) and positions
    already in ``modified_positions`` (budget enforcement, see module
    docstring). If the input has few or no eligible positions — the "input
    is very short" edge case — this naturally returns a short or empty list;
    no special-casing is needed here, `perturb_step` reports it via `note`.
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
    """Exactly re-score every candidate; keep the first strict improvement over `current_length`.

    "First strict improvement" (not "greatest ever, ties broken arbitrarily")
    matches `numpy.argmax`'s first-occurrence tie-breaking, which is what
    the reference's `select_best` uses (`pred_len.argmax()`,
    `reference/src/base_attack.py:174`) — since `candidates` is generated in
    a fixed, deterministic order (position order, then gradient-rank order),
    this keeps selection deterministic under a fixed seed.

    Returns:
        ``(winning_candidate, new_length)``, or ``None`` if no candidate's
        real generated length strictly exceeds ``current_length`` — the "no
        candidate improves the objective" edge case. Unlike the reference
        (which always moves to the argmax candidate even when it isn't an
        improvement, separately tracking a "best ever seen" text), this
        library never applies a non-improving candidate: `applied=False`
        instead, so `ids` monotonically non-decreases in real length across
        applied iterations. Flagged as a deliberate simplification, not a
        reproduction of the reference's exact behavior.
    """
    best: tuple[_Candidate, int] | None = None
    best_length = current_length
    for candidate in candidates:
        result = adapter.generate_and_count(candidate.ids, max_new_tokens)
        if result.length > best_length:
            best_length = result.length
            best = (candidate, result.length)
    return best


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
    """Run one iteration of the gradient-guided perturbation search.

    Args:
        adapter: The model adapter to search against.
        ids: Current input ids, shape ``[1, seq_len]``.
        objective_fn: A registered objective (see `objectives.py`),
            e.g. `objectives.leave_eos_target_loss`.
        modified_positions: Positions already changed by prior iterations.
        perturbation_budget: Maximum number of positions allowed to differ
            from the ORIGINAL input across the whole attack.
        max_new_tokens: Generation cap, passed through to the adapter.
        candidates_per_position: Max shortlisted substitutions exactly
            re-scored per eligible position (`config["candidates_per_position"]`;
            see module docstring for why this is a config field, not a
            hard-coded constant).
        seed: RNG seed; re-applied every call so this function is
            independently deterministic given identical arguments (see
            `_compute_gradient`'s docstring — nothing in this module is
            actually stochastic, but this keeps the seed contract honest if
            that ever changes).

    Returns:
        An :class:`IterationResult`. Never raises for the edge cases this
        module is required to handle (budget exhausted, very short/exhausted
        input, no improving candidate, missing EOS token, MPS-unsupported
        op) — each degrades to ``applied=False`` with an explanatory
        ``note`` rather than crashing the caller's loop. Errors outside
        those categories (e.g. a genuinely malformed adapter) still
        propagate; this function does not swallow all exceptions
        indiscriminately.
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
