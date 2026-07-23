"""Configuration schema and validation for the efficiency attack.

Every hyperparameter the attack needs comes from a single JSON-serializable
``dict`` (the task spec's `config` argument to :meth:`Attacker.run`). Nothing
in the library may hard-code a value that belongs here. This module is the
single place that knows the schema, the defaults, and the validation rules;
everything else just reads an already-validated config.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

_ALLOWED_DEVICES = ("cpu", "mps")


class ConfigError(ValueError):
    """Raised when a config field is missing, the wrong type, or out of range.

    The message always names the offending field and the reason, so a
    reviewer (or a caller debugging a bad config) never has to guess which
    key was wrong.
    """


@dataclass(frozen=True)
class _FieldSpec:
    """Describes one config field: its type, default, and validation rule."""

    type_: type
    default: Any
    validator: Callable[[Any], None] | None = None
    doc: str = ""


def _positive_int(name: str) -> Callable[[Any], None]:
    def _check(value: Any) -> None:
        if value <= 0:
            raise ConfigError(f"config[{name!r}] must be > 0, got {value!r}")

    return _check


def _one_of(name: str, choices: tuple[Any, ...]) -> Callable[[Any], None]:
    def _check(value: Any) -> None:
        if value not in choices:
            raise ConfigError(
                f"config[{name!r}] must be one of {choices!r}, got {value!r}"
            )

    return _check


# Field name -> spec. This is the single source of truth for the schema.
# Stage 5 (objectives.py) and Stage 6 (perturbation.py) register the valid
# `objective` names into the objectives registry; this module only checks
# that `objective` is a non-empty string, not that it names a real objective,
# to avoid a circular import between config.py and objectives.py.
CONFIG_SCHEMA: dict[str, _FieldSpec] = {
    "seed": _FieldSpec(
        type_=int,
        default=0,
        doc="RNG seed. Same config + same input must produce the same result.",
    ),
    "device": _FieldSpec(
        type_=str,
        default="cpu",
        validator=_one_of("device", _ALLOWED_DEVICES),
        doc='Compute device: "cpu" or "mps". Unsupported MPS ops fall back to CPU.',
    ),
    "max_iterations": _FieldSpec(
        type_=int,
        default=10,
        validator=_positive_int("max_iterations"),
        doc="Maximum number of attack loop iterations (outer search steps).",
    ),
    "perturbation_budget": _FieldSpec(
        type_=int,
        default=3,
        validator=_positive_int("perturbation_budget"),
        doc="Maximum number of tokens that may be modified in adv_x.",
    ),
    "objective": _FieldSpec(
        type_=str,
        default="leave_eos_target",
        doc="Name of the registered attack objective to optimize (see objectives.py).",
    ),
    "max_new_tokens": _FieldSpec(
        type_=int,
        default=64,
        validator=_positive_int("max_new_tokens"),
        doc="Generation cap used by the cost metric and by candidate re-scoring.",
    ),
    "candidates_per_position": _FieldSpec(
        type_=int,
        default=10,
        validator=_positive_int("candidates_per_position"),
        doc=(
            "Max HotFlip-shortlisted substitutions exactly re-scored per "
            "eligible position, per iteration. The reference implementation "
            "uses 50 (reference/src/my_attack.py:122); the default here is "
            "smaller because exact re-scoring means one real model.generate() "
            "call per candidate, and 50 per position is impractical on CPU "
            "for real (non-tiny-test) models — see docs/PROGRESS.md, Stage 8."
        ),
    ),
}


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a user-supplied config dict and fill in defaults.

    Args:
        config: A JSON-serializable dict of hyperparameters. Any field in
            :data:`CONFIG_SCHEMA` may be omitted, in which case its default
            is used. Unknown keys are rejected rather than silently ignored,
            since a typo'd key would otherwise fall back to a default
            without the caller ever finding out.

    Returns:
        A new dict containing every field in :data:`CONFIG_SCHEMA`, with
        defaults filled in for anything the caller omitted. This is the
        "effective config" that gets echoed back into ``logs`` so a reviewer
        can reconstruct exactly what ran.

    Raises:
        ConfigError: If a field has the wrong type, fails its validation
            rule, or if ``config`` contains a key not in the schema. The
            error message always names the offending field and the reason.
    """
    if not isinstance(config, dict):
        raise ConfigError(f"config must be a dict, got {type(config).__name__}")

    unknown_keys = set(config) - set(CONFIG_SCHEMA)
    if unknown_keys:
        raise ConfigError(
            f"config contains unknown field(s) {sorted(unknown_keys)!r}; "
            f"valid fields are {sorted(CONFIG_SCHEMA)!r}"
        )

    effective: dict[str, Any] = {}
    for name, spec in CONFIG_SCHEMA.items():
        if name in config:
            value = config[name]
            # bool is a subclass of int in Python; reject it explicitly so
            # `seed: True` doesn't silently pass an int check.
            if spec.type_ is int and isinstance(value, bool):
                raise ConfigError(
                    f"config[{name!r}] must be {spec.type_.__name__}, got bool"
                )
            if not isinstance(value, spec.type_):
                raise ConfigError(
                    f"config[{name!r}] must be {spec.type_.__name__}, "
                    f"got {type(value).__name__}"
                )
            if spec.validator is not None:
                spec.validator(value)
            effective[name] = value
        else:
            effective[name] = spec.default
            logger.debug("config[%r] not provided, using default %r", name, spec.default)

    return effective
