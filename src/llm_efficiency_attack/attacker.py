"""Public entry point: the ``Attacker`` class.

This module intentionally does not import ``torch.nn``, inspect
``model.config``, or call generation/forward methods directly — the only
model-specific work here is resolving a tokenizer for the model (see
:meth:`Attacker._resolve_tokenizer`) and constructing the right adapter via
:func:`~llm_efficiency_attack.adapters.factory.build_adapter`. Everything
else in :meth:`Attacker.run` goes through the adapter interface and the
Stage 5/6 objective/perturbation modules. Keeping this file free of
model-specific logic is a hard requirement from the task spec: swapping in a
different model must never require changing library code.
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
    """Generalized white-box efficiency attack for Hugging Face LLMs.

    Given a loaded Hugging Face model (seq2seq or causal), this attacker
    searches for a small perturbation of an input that increases the
    model's generation cost (measured via decoded output length) while
    respecting a strict perturbation budget. It generalizes the NMTSloth
    (FSE'22) attack — see ``docs/REFERENCE_NOTES.md`` for the reference
    algorithm this is based on, and ``docs/PROGRESS.md`` for what each
    stage of this implementation built and why.

    Example:
        >>> from llm_efficiency_attack import Attacker
        >>> attack = Attacker(model)
        >>> adv_x, logs = attack.run(x, config)
    """

    def __init__(self, model: Any) -> None:
        """Wrap a Hugging Face model for attack.

        Args:
            model: A loaded Hugging Face `PreTrainedModel` (seq2seq or
                causal LM), from `from_pretrained(...)`. The required public
                API is exactly ``Attacker(model)`` — no separate tokenizer
                argument — so the matching tokenizer is loaded automatically
                from ``model.name_or_path`` (the identifier
                `from_pretrained` was originally called with; every HF
                model sets this). The adapter is built immediately on CPU
                (architecture detection doesn't depend on device); if
                `run`'s config requests a different device, the adapter is
                retargeted in place at the start of that call — `config`,
                where `device` lives, isn't available until then.

        Raises:
            ValueError: If no tokenizer can be resolved for `model` (it
                wasn't loaded via `from_pretrained`, so `model.name_or_path`
                is missing or empty), naming what was found.
            UnsupportedModelError: If `model` is not a generation-capable
                Hugging Face model (see
                `adapters.factory.build_adapter`).
        """
        tokenizer = self._resolve_tokenizer(model)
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
        """Run the efficiency attack on a single input.

        Control flow: validate `config` and resolve the objective by name
        (fail fast on either) -> retarget the adapter's device if `config`
        asks for one different from construction time -> seed everything ->
        repeatedly call `perturbation.perturb_step` (Stage 6), each call
        scoring candidates and applying the best one, recording an entry in
        `logs["iterations"]` regardless of whether anything was applied ->
        stop the moment an iteration doesn't apply a change (since
        `perturb_step` is deterministic given the same `(ids,
        modified_positions)`, a non-applying iteration would just repeat
        identically forever — stopping early avoids wasted computation, not
        just hitting `max_iterations`) or once `max_iterations` is reached
        -> decode the final ids back to text -> measure the before/after
        cost comparison once at the end via `metrics.compare_cost` -> return.

        Args:
            x: The benign input text.
            config: A JSON-serializable dict of hyperparameters. See
                :data:`llm_efficiency_attack.config.CONFIG_SCHEMA` for the
                full field list, types, and defaults. Validated via
                :func:`llm_efficiency_attack.config.validate_config` before
                any attack logic runs, so malformed config fails fast with
                a message naming the offending field.

        Returns:
            A tuple ``(adv_x, logs)``:
                - ``adv_x``: the adversarial input text. Guaranteed to
                  differ from ``x`` at no more than
                  ``config["perturbation_budget"]`` token positions — see
                  `perturbation.py`'s module docstring for exactly how that
                  guarantee is constructed, not just checked.
                - ``logs``: a JSON-serializable dict:
                  ``config`` (the effective, defaults-filled config),
                  ``iterations`` (one entry per loop iteration with
                  ``objective_value``, ``cost_length``,
                  ``perturbation_size``, ``elapsed_seconds``, ``applied``,
                  and ``note``), ``num_iterations_run``,
                  ``final_perturbation_size``, ``total_elapsed_seconds``,
                  and ``cost_comparison`` (benign vs. adversarial length,
                  from `metrics.compare_cost`).

        Raises:
            ConfigError: If ``config`` is invalid — see
                :class:`llm_efficiency_attack.config.ConfigError`.
            ObjectiveError: If ``config["objective"]`` doesn't name a
                registered objective — see
                :class:`llm_efficiency_attack.objectives.ObjectiveError`.
        """
        effective_config = validate_config(config)
        objective_fn = get_objective(effective_config["objective"])
        logger.debug("Validated config for run(): %r", effective_config)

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
                logger.debug(
                    "iteration %d applied no change (%s), stopping search early",
                    iteration,
                    result.note,
                )
                break

        adv_x = self._adapter.decode(ids)
        total_elapsed = time.monotonic() - run_start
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
