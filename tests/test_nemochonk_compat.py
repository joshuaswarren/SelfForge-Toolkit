"""Unit tests for scripts/nemochonk_compat.py (Workbook #248)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import nemochonk_compat as nc  # noqa: E402


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_sm12x_selects_b12x_linear_and_optional_packed_moe(capability):
    args = nc.nemochonk_serve_args(capability)
    assert args[:6] == [
        "--tokenizer-mode", "mistral", "--config-format", "mistral",
        "--enable-auto-tool-choice", "--tool-call-parser",
    ]
    assert args[-2:] == ["--linear-backend", "b12x"]
    assert "--moe-backend" not in args

    packed = nc.nemochonk_serve_args(capability, packed_moe=True)
    assert packed[-4:] == ["--linear-backend", "b12x", "--moe-backend", "b12x"]


def test_supported_non_sm12x_uses_standard_backends():
    args = nc.nemochonk_serve_args((10, 0), packed_moe=True)
    assert "--linear-backend" not in args
    assert "--moe-backend" not in args
    assert args[-2:] == ["--reasoning-parser", "mistral"]


def test_nemochonk_rejects_below_sm90_and_bad_capabilities():
    with pytest.raises(ValueError, match="requires compute capability >= 9.0"):
        nc.nemochonk_serve_args((8, 9))
    for bad in ("sm120", (12,), (12, 0, 0), (12.0, 0), (True, 0), None):
        with pytest.raises(TypeError, match="capability"):
            nc.nemochonk_serve_args(bad)
    for bad in ((-1, 0), (12, 10)):
        with pytest.raises(ValueError, match="capability values"):
            nc.nemochonk_serve_args(bad)
    with pytest.raises(TypeError, match="packed_moe"):
        nc.nemochonk_serve_args((12, 0), packed_moe=1)


def test_valid_tool_call_ids_round_trip_unchanged():
    normalizer = nc.ToolCallIdNormalizer(reserved_ids=["abcXYZ123"])
    assert normalizer.normalize("abcXYZ123") == "abcXYZ123"
    assert normalizer.restore("abcXYZ123") == "abcXYZ123"


def test_invalid_tool_call_ids_are_stable_base62_and_reversible():
    source_ids = ["call_123", "call_123", "tool:call/Ω", "x" * 200]
    normalizer = nc.ToolCallIdNormalizer()
    normalized = [normalizer.normalize(value) for value in source_ids]
    assert normalized[0] == normalized[1]
    assert all(re.fullmatch(r"[A-Za-z0-9]{9}", value) for value in normalized)
    assert len(set(normalized)) == 3
    assert [normalizer.restore(value) for value in normalized] == source_ids


def test_normalization_is_deterministic_across_instances():
    first = nc.ToolCallIdNormalizer()
    second = nc.ToolCallIdNormalizer()
    assert first.normalize("call_123") == second.normalize("call_123")


def test_reserved_valid_id_wins_over_generated_hash_collision():
    normalizer = nc.ToolCallIdNormalizer(reserved_ids=["AAAAAAAAA"])
    with patch.object(nc, "_base62_9", side_effect=["AAAAAAAAA", "BBBBBBBBB"]):
        assert normalizer.normalize("invalid-id") == "BBBBBBBBB"
    assert normalizer.normalize("AAAAAAAAA") == "AAAAAAAAA"
    assert normalizer.restore("BBBBBBBBB") == "invalid-id"
    assert normalizer.restore("AAAAAAAAA") == "AAAAAAAAA"


def test_generated_hash_collision_uses_deterministic_retry():
    normalizer = nc.ToolCallIdNormalizer()
    with patch.object(nc, "_base62_9", side_effect=["AAAAAAAAA", "AAAAAAAAA", "BBBBBBBBB"]):
        assert normalizer.normalize("first") == "AAAAAAAAA"
        assert normalizer.normalize("second") == "BBBBBBBBB"
    assert normalizer.restore("AAAAAAAAA") == "first"
    assert normalizer.restore("BBBBBBBBB") == "second"


def test_later_unreserved_valid_id_collision_fails_loudly():
    normalizer = nc.ToolCallIdNormalizer()
    with patch.object(nc, "_base62_9", return_value="AAAAAAAAA"):
        normalizer.normalize("invalid-id")
    with pytest.raises(ValueError, match="reserve all valid conversation IDs"):
        normalizer.normalize("AAAAAAAAA")


def test_tool_call_id_rejects_unknown_restore_and_bad_inputs():
    normalizer = nc.ToolCallIdNormalizer()
    with pytest.raises(KeyError, match="unknown normalized tool_call_id"):
        normalizer.restore("AAAAAAAAA")
    for bad in (None, 123, b"call"):
        with pytest.raises(TypeError, match="tool_call_id"):
            normalizer.normalize(bad)
    with pytest.raises(ValueError, match="must not be empty"):
        normalizer.normalize("")
    with pytest.raises(TypeError, match="tool_call_id"):
        nc.ToolCallIdNormalizer(reserved_ids=[None])


@pytest.mark.parametrize("value,expected", [
    (None, "high"),
    (" LOW ", "low"),
    ("minimal", "low"),
    ("off", "low"),
    ("medium", "high"),
    ("moderate", "high"),
    ("high", "high"),
    ("xhigh", "max"),
    ("maximum", "max"),
    ("ultra", "max"),
    (0, "low"),
    (0.333, "low"),
    (1 / 3, "high"),
    (0.5, "high"),
    (2 / 3, "max"),
    (1, "max"),
    ("0.1", "low"),
    ("0.8", "max"),
])
def test_reasoning_effort_normalizes_aliases_numbers_and_default(value, expected):
    assert nc.validate_reasoning_effort_floor(value) == expected


def test_reasoning_effort_floor_accepts_equal_and_higher_levels():
    assert nc.validate_reasoning_effort_floor("high", "medium") == "high"
    assert nc.validate_reasoning_effort_floor("max", "high") == "max"
    assert nc.validate_reasoning_effort_floor("max", 2 / 3) == "max"


@pytest.mark.parametrize("requested,minimum", [
    ("low", "high"),
    ("off", "medium"),
    ("medium", "max"),
    (0.5, "max"),
])
def test_reasoning_effort_floor_rejects_regressions(requested, minimum):
    with pytest.raises(ValueError, match="below required floor"):
        nc.validate_reasoning_effort_floor(requested, minimum)


@pytest.mark.parametrize("bad", ["unknown", "", "1.2", -0.1, 1.1, float("nan"), float("inf")])
def test_reasoning_effort_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        nc.validate_reasoning_effort_floor(bad)


@pytest.mark.parametrize("bad", [True, False, [], {}])
def test_reasoning_effort_rejects_wrong_types(bad):
    with pytest.raises(TypeError):
        nc.validate_reasoning_effort_floor(bad)


def test_reasoning_effort_floor_is_also_validated():
    with pytest.raises(ValueError, match="unknown reasoning_effort floor"):
        nc.validate_reasoning_effort_floor("high", "extreme")
    with pytest.raises(TypeError, match="reasoning_effort floor"):
        nc.validate_reasoning_effort_floor("high", True)
