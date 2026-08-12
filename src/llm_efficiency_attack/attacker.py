"""Public entry point: the ``Attacker`` class.

This file has no model-specific logic itself — it only resolves a tokenizer
and builds an adapter (see `_resolve_tokenizer`, `__init__`); everything
else routes through the adapter interface plus `objectives.py`/`perturbation.py`.
Swapping in a different model must never require touching library code.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from transformers import AutoTokenizer

from .adapters.base import resolve_device
from .adapters.factory import build_adapter
from .config import validate_config
from .metrics import compare_cost
from .objectives import get_objective
from .perturbation import perturb_step

logger = logging.getLogger(__name__)


class Attacker:
    """Generalized white-box efficiency attack for Hugging Face LLMs (seq2seq or causal).

    See docs/REFERENCE_NOTES.md for the reference algorithm and
    docs/PROGRESS.md for what each stage built.

    Example:
        >>> from llm_efficiency_attack import Attacker
        >>> attack = Attacker(model)
        >>> adv_x, logs = attack.run(x, config)
    """

    def __init__(self, model: Any) -> None:
        """Wrap a Hugging Face model loaded via `from_pretrained(...)`."""
        # Required public API is exactly `Attacker(model)` — no tokenizer
        # arg — so the matching tokenizer is auto-resolved from
        # model.name_or_path (set by every HF `from_pretrained` call).
        tokenizer = self._resolve_tokenizer(model)
        # Built on CPU now since architecture detection doesn't need a
        # device; config (where `device` lives) isn't available until
        # run() is called, so run() retargets via adapter.to() if needed.
        self._adapter = build_adapter(model, tokenizer, device="cpu")
        logger.debug("Attacker constructed for model type %s", type(model).__name__)

    @staticmethod
    def _resolve_tokenizer(model: Any) -> Any:
        name_or_path = getattr(model, "name_or_path", None)
        if not name_or_path:
            raise ValueError(
                f"could not resolve a tokenizer for model {type(model).__name__}: "
                "model.name_or_path is missing or empty. Attacker(model) only "
                "accepts models loaded via `from_pretrained(...)`, since that is "
                "how the matching tokenizer is found automatically."
            )
        return AutoTokenizer.from_pretrained(name_or_path)

    def run(self, x: str, config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Search for adv_x: a budget-limited perturbation of x with higher generation cost.

        Returns (adv_x, logs) — see README.md for the exact `logs` shape.
        Raises ConfigError / ObjectiveError if `config` or
        `config["objective"]` is invalid.
        """
        effective_config = validate_config(config)
        objective_fn = get_objective(effective_config["objective"])
        logger.debug("Validated config for run(): %r", effective_config)

        # Retarget device now, not at __init__ time — see __init__'s comment.
        target_device = resolve_device(effective_config["device"])
        if self._adapter.device != target_device:
            self._adapter.to(effective_config["device"])

        seed = effective_config["seed"]
        max_new_tokens = effective_config["max_new_tokens"]
        perturbation_budget = effective_config["perturbation_budget"]
        candidates_per_position = effective_config["candidates_per_position"]

        ids = self._adapter.encode(x)
        modified_positions: frozenset[int] = frozenset()
        iteration_logs: list[dict[str, Any]] = []
        run_start = time.monotonic()

        for iteration in range(effective_config["max_iterations"]):
            iteration_start = time.monotonic()
            result = perturb_step(
                self._adapter,
                ids,
                objective_fn,
                modified_positions,
                perturbation_budget,
                max_new_tokens,
                candidates_per_position,
                seed,
            )
            iteration_logs.append(
                {
                    "iteration": iteration,
                    "applied": result.applied,
                    "objective_value": result.objective_value,
                    "cost_length": result.cost_length,
                    "perturbation_size": len(result.modified_positions),
                    "elapsed_seconds": time.monotonic() - iteration_start,
                    "note": result.note,
                }
            )
            ids = result.ids
            modified_positions = result.modified_positions
            if not result.applied:
                # perturb_step is deterministic given the same (ids,
                # modified_positions), so a non-applying iteration would
                # just repeat identically forever — stop now rather than
                # burn through the remaining max_iterations for nothing.
                logger.debug(
                    "iteration %d applied no change (%s), stopping search early",
                    iteration,
                    result.note,
                )
                break

        adv_x = self._adapter.decode(ids)
        total_elapsed = time.monotonic() - run_start
        # One real, independent before/after check — not just trusting the
        # search loop's own internal cost_length bookkeeping.
        cost_comparison = compare_cost(self._adapter, x, adv_x, max_new_tokens, seed)

        logs: dict[str, Any] = {
            "config": effective_config,
            "iterations": iteration_logs,
            "num_iterations_run": len(iteration_logs),
            "final_perturbation_size": len(modified_positions),
            "total_elapsed_seconds": total_elapsed,
            "cost_comparison": cost_comparison.to_dict(),
        }
        return adv_x, logs
