"""Tests for JSON serialization and fingerprint helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ticket_leakage.utils import fingerprint, to_jsonable, write_json, write_text


@dataclass
class Sample:
    name: str
    value: float


def test_numpy_values_are_converted():
    payload = to_jsonable(
        {
            "integer": np.int64(3),
            "floating": np.float64(1.5),
            "array": np.array([1, 2, 3]),
            "boolean": np.bool_(True),
        }
    )
    assert payload == {
        "integer": 3,
        "floating": 1.5,
        "array": [1, 2, 3],
        "boolean": True,
    }
    json.dumps(payload, allow_nan=False)


def test_non_finite_values_become_null():
    payload = to_jsonable({"nan": float("nan"), "inf": float("inf")})
    assert payload == {"nan": None, "inf": None}
    json.dumps(payload, allow_nan=False)


def test_missing_values_become_null():
    assert to_jsonable(pd.NA) is None
    assert to_jsonable(pd.NaT) is None


def test_timestamps_and_timedeltas():
    payload = to_jsonable(
        {
            "timestamp": pd.Timestamp("2025-01-02T03:04:05"),
            "delta": pd.Timedelta(hours=2),
        }
    )
    assert payload["timestamp"] == "2025-01-02T03:04:05"
    assert "2" in payload["delta"]


def test_dataclass_and_nested_structures():
    payload = to_jsonable(
        {
            "sample": Sample(name="a", value=1.25),
            "nested": (1, {"two": np.array([2, 3])}),
        }
    )
    assert payload["sample"] == {"name": "a", "value": 1.25}
    assert payload["nested"] == [1, {"two": [2, 3]}]


def test_sets_are_sorted_for_determinism():
    first = to_jsonable({"values": {"b", "a", "c"}})
    second = to_jsonable({"values": {"c", "b", "a"}})
    assert first == second == {"values": ["a", "b", "c"]}


def test_objects_with_to_dict_are_expanded():
    class WithDict:
        def to_dict(self):
            return {"k": 1}

    assert to_jsonable(WithDict()) == {"k": 1}


def test_fingerprint_is_stable_and_sensitive():
    first = fingerprint({"a": 1, "b": [2, 3]})
    second = fingerprint({"b": [2, 3], "a": 1})
    third = fingerprint({"a": 1, "b": [2, 4]})
    assert first == second
    assert first != third
    assert len(first) == 16
    assert all(character in "0123456789abcdef" for character in first)


def test_fingerprint_handles_numpy_and_nan():
    first = fingerprint({"values": np.array([1.0, np.nan])})
    second = fingerprint({"values": [1.0, None]})
    assert first == second


def test_write_json_and_text_create_parents(tmp_path):
    json_path = write_json(tmp_path / "nested" / "payload.json", {"a": np.int64(1)})
    text_path = write_text(tmp_path / "nested" / "note.txt", "hello")
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"a": 1}
    assert text_path.read_text(encoding="utf-8") == "hello"
