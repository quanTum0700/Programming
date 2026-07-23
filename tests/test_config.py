"""Tests for llm_efficiency_attack.config.validate_config."""

import pytest

from llm_efficiency_attack.config import CONFIG_SCHEMA, ConfigError, validate_config


def test_defaults_used_when_config_empty():
    effective = validate_config({})
    assert effective["seed"] == 0
    assert effective["device"] == "cpu"
    assert effective["max_iterations"] == 10
    assert effective["perturbation_budget"] == 3
    assert effective["objective"] == "leave_eos_target"
    assert effective["max_new_tokens"] == 64
    assert effective["candidates_per_position"] == 10
    assert set(effective) == set(CONFIG_SCHEMA)


def test_valid_full_config_overrides_defaults():
    config = {
        "seed": 42,
        "device": "mps",
        "max_iterations": 5,
        "perturbation_budget": 1,
        "objective": "increase_length",
        "max_new_tokens": 16,
        "candidates_per_position": 20,
    }
    effective = validate_config(config)
    assert effective == config


def test_partial_config_fills_remaining_defaults():
    effective = validate_config({"seed": 7})
    assert effective["seed"] == 7
    assert effective["device"] == "cpu"


def test_config_must_be_dict():
    with pytest.raises(ConfigError, match="config must be a dict"):
        validate_config(["not", "a", "dict"])  # type: ignore[arg-type]


def test_unknown_field_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config({"not_a_real_field": 1})


@pytest.mark.parametrize(
    "field,value,expected_type",
    [
        ("seed", "0", "int"),
        ("device", 1, "str"),
        ("max_iterations", "10", "int"),
        ("perturbation_budget", 3.0, "int"),
        ("objective", 123, "str"),
        ("max_new_tokens", None, "int"),
    ],
)
def test_wrong_type_rejected(field, value, expected_type):
    with pytest.raises(ConfigError, match=f"config\\[{field!r}\\] must be {expected_type}"):
        validate_config({field: value})


def test_bool_rejected_for_int_field():
    with pytest.raises(ConfigError, match="must be int, got bool"):
        validate_config({"seed": True})


def test_invalid_device_choice():
    with pytest.raises(ConfigError, match="must be one of"):
        validate_config({"device": "cuda"})


@pytest.mark.parametrize(
    "field", ["max_iterations", "perturbation_budget", "max_new_tokens", "candidates_per_position"]
)
def test_non_positive_int_fields_rejected(field):
    with pytest.raises(ConfigError, match="must be > 0"):
        validate_config({field: 0})
    with pytest.raises(ConfigError, match="must be > 0"):
        validate_config({field: -1})


def test_error_message_names_offending_field():
    with pytest.raises(ConfigError) as exc_info:
        validate_config({"device": "tpu"})
    assert "device" in str(exc_info.value)
