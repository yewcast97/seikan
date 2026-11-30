"""The canonical DSL identity (``dsl.identity.canonical_dsl_hash``): two spellings of the same
rules share one hash, a changed rule moves it, and a document the build cannot perform has none.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from seikan.dsl.identity import _canonical_payload
from seikan.dsl.schema import canonical_dsl_hash

_DSL = {
    "name": "t",
    "data": {"targets": ["target"]},
    "entry": {
        "type": "threshold",
        "left": {"type": "field", "column": "close"},
        "op": "<",
        "right": {"type": "constant", "value": 100.0},
    },
    "params": {"horizon": 5},
}


def test_hash_fills_defaults_and_sorts_keys():
    explicit = {
        "params": {"horizon": 5, "direction": "longonly"},  # explicit default + reordered keys
        "entry": _DSL["entry"],
        "data": {"targets": ["target"], "external": {}},  # explicit default beside the names
        "name": "t",
    }
    assert canonical_dsl_hash(_DSL) == canonical_dsl_hash(explicit)


def test_hash_changes_with_the_rules():
    other = {**_DSL, "params": {"horizon": 10}}
    assert canonical_dsl_hash(_DSL) != canonical_dsl_hash(other)


def test_hash_drops_none_valued_optional_fields():
    # `exclude_none`: an optional field left at None contributes NOTHING to the payload, so a
    # document written before the field existed, one omitting it, and one spelling it `null`
    # canonicalize to ONE identity — which is what makes a new `None`-defaulted optional field
    # hash-safe (it appears only when used), exactly like a new node type.
    payload = json.loads(_canonical_payload(_DSL))
    assert "description" not in payload
    assert "features" not in payload["params"] and "benchmark" not in payload["params"]
    assert "start" not in payload["data"] and "end" not in payload["data"]
    assert "name" not in payload["entry"]["right"]  # a scalar constant's absent name
    # Explicit-null spellings hash like omission, at every one of those sites.
    spelled = [
        {**_DSL, "description": None},
        {**_DSL, "params": {"horizon": 5, "features": None, "benchmark": None}},
        {**_DSL, "data": {"targets": ["target"], "start": None, "end": None}},
        {
            **_DSL,
            "entry": {
                **_DSL["entry"],
                "right": {"type": "constant", "value": 100.0, "name": None},
            },
        },
    ]
    for doc in spelled:
        assert canonical_dsl_hash(doc) == canonical_dsl_hash(_DSL), doc
    # A SET optional field still moves the identity.
    assert canonical_dsl_hash({**_DSL, "description": "x"}) != canonical_dsl_hash(_DSL)


def test_hash_outcome_omitted_and_empty_share_one_identity():
    # `outcome` is non-optional with a default factory: omitted, `{}` and the spelled-out default
    # all canonicalize to the SAME filled object — one measurement, one identity. An explicit
    # `null` is a second spelling of the same default and refuses instead of forking the hash.
    empty = {**_DSL, "params": {"horizon": 5, "outcome": {}}}
    spelled = {**_DSL, "params": {"horizon": 5, "outcome": {"series": "target", "kind": "pct"}}}
    assert canonical_dsl_hash(_DSL) == canonical_dsl_hash(empty) == canonical_dsl_hash(spelled)
    with pytest.raises(ValidationError):
        canonical_dsl_hash({**_DSL, "params": {"horizon": 5, "outcome": None}})


def test_hash_rejects_invalid_dsl():
    with pytest.raises(ValidationError):
        canonical_dsl_hash({**_DSL, "exit": {"type": "threshold"}})  # extra="forbid"


def test_hash_rejects_n_rotations_as_an_unknown_key():
    # `n_rotations` is not a DSL field — a thesis carrying it is invalid input (extra="forbid"),
    # never silently accepted under an identity that does not describe it.
    with pytest.raises(ValidationError):
        canonical_dsl_hash({**_DSL, "params": {"horizon": 5, "n_rotations": 1000}})


@pytest.mark.parametrize(
    "params",
    [
        {"horizon": 5, "oos_fraction": 0.3},
        {"horizon": 5, "selection_mode": "in_sample"},
    ],
)
def test_hash_rejects_the_holdout_keys(params):
    # There is no split, so a thesis declaring one describes a run this build cannot perform:
    # extra="forbid" makes it exit-3 invalid input rather than a silently ignored key that would
    # hash to the same identity as an honest thesis.
    with pytest.raises(ValidationError):
        canonical_dsl_hash({**_DSL, "params": params})


@pytest.mark.parametrize(
    "data",
    [
        {"targets": ["target"], "target_column": "y10"},
        {"targets": ["target"], "external": {"iv": {"column": "iv30"}}},
    ],
    ids=["target-column", "feed-column"],
)
def test_hash_rejects_the_column_fields_bound_at_the_invocation(data):
    # WHICH column of a CSV answers a key is bound at invocation (`--column KEY=COL`), like which
    # file does — so a thesis carrying either column field describes a document this build cannot
    # hash. Refusing it is the point: under a silently-ignored key the SAME hash would stand for
    # two different runs, one of them reading a column the run never honoured.
    with pytest.raises(ValidationError):
        canonical_dsl_hash({**_DSL, "data": data})


def test_lag_omitted_periods_hashes_like_explicit_one():
    lagged = {**_DSL, "entry": {"type": "lag", "condition": _DSL["entry"]}}
    explicit = {**_DSL, "entry": {"type": "lag", "condition": _DSL["entry"], "periods": 1}}
    assert canonical_dsl_hash(lagged) == canonical_dsl_hash(explicit)
    assert canonical_dsl_hash(lagged) != canonical_dsl_hash(_DSL)


_BETA = {
    "type": "threshold",
    "left": {
        "type": "rolling_agg",
        "input": {"type": "change", "input": {"type": "field", "column": "close"}, "kind": "diff"},
        "window": {"axis": "N"},
        "agg": "std",
    },
    "op": ">",
    "right": {"type": "constant", "value": 1.0},
}


def test_hash_axes_null_and_omitted_share_one_identity():
    assert canonical_dsl_hash({**_DSL, "axes": None}) == canonical_dsl_hash(_DSL)


def test_hash_shared_axes_move_the_identity():
    a = {**_DSL, "entry": _BETA, "axes": {"N": [20, 60]}}
    b = {**_DSL, "entry": _BETA, "axes": {"N": [20, 90]}}
    assert canonical_dsl_hash(a) != canonical_dsl_hash(b)
    # the listed spelling of the same two windows is a DIFFERENT document (a different
    # cell count under repeated sites), so it hashes apart too
    listed = {**_DSL, "entry": {**_BETA, "left": {**_BETA["left"], "window": [20, 60]}}}
    assert canonical_dsl_hash(a) != canonical_dsl_hash(listed)


def test_hash_rejects_unused_axis():
    with pytest.raises(ValidationError):
        canonical_dsl_hash({**_DSL, "axes": {"N": [20, 60]}})
