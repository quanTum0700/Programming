"""Config schema and validation. Single source of truth for hyperparameters."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

_ALLOWED_DEVICES = ("cpu", "mps")


class ConfigError(ValueError):
    """Bad config field: message names the field and the reason."""


@dataclass(frozen=True)
class _FieldSpec:
    """One config field: its type, default, and validation rule."""

    type_: type
    default: Any
    validator: Callable[[Any], None] | None = None
    doc: str = ""


def _positive_int(name: str) -> Callable[[Any], None]:
    # Returns a validator closure so CONFIG_SCHEMA can reuse this check by name.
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


# `objective` is only checked here as "must be a non-empty string" — the
# actual name lookup happens in objectives.py's registry, to avoid a
# circular import between the two modules.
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
        # Reference hard-codes 50 (reference/src/my_attack.py:122). Made
        # configurable per CLAUDE.md's "nothing hard-coded" rule; default
        # lowered to 10 because each candidate costs one real
        # model.generate() call, and 50/position was too slow on CPU
        # against a real model (see docs/PROGRESS.md, Stage 8).
        doc="Max candidates exactly re-scored per position, per iteration.",
    ),
}


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate config against CONFIG_SCHEMA and fill in defaults.

    Rejects unknown keys (a typo'd key should never silently fall back to
    a default) and returns a new dict with every field present — the
    "effective config" echoed back into `logs`.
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
