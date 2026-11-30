"""The one timestamp rule (``seikan.timestamps``): the scalar form, its column twin, and the
readers that hold their input to it."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

import seikan.timestamps
from seikan.checklist._read import as_timestamp
from seikan.dsl.schema import DataSpec
from seikan.timestamps import bar_spacing, parse_timestamp, parse_timestamp_column

ACCEPTED = [
    "2024-01-31",
    "2024-01-31T09:30:00",
    "2024-01-31 09:30:00",
    "2024-01-31T09:30:00.123456789",
    "2024-01-31T09:30:00.1234567890",  # zeros past the ninth digit name the same instant
    "2024",
    "20240131",
    "2500-01-01",  # past the nanosecond clock's range: read at its own resolution
]
#: spelling → the reason the rule gives, in the order it tests them.
REFUSED = {
    "01/02/2024": "is not a strict ISO-8601 timestamp",
    "1 Jan 2020": "is not a strict ISO-8601 timestamp",
    "2024-13-01": "is not a strict ISO-8601 timestamp",
    "2024-01-31 ": "is not a strict ISO-8601 timestamp",
    "": "parses to NaT",
    "NaT": "parses to NaT",
    "2024-01-31T09:30:00Z": "carries a timezone",
    "2024-01-31T09:30:00+01:00": "carries a timezone",
    "2024-01-31T00:00:00.0000000001": "carries fractional seconds past the nanosecond",
    # a timezone AND digits past the nanosecond: the timezone is named first
    "2024-01-31T00:00:00.0000000001+01:00": "carries a timezone",
}


@pytest.mark.parametrize("text", ACCEPTED)
def test_an_accepted_spelling_is_the_instant_it_names(text):
    ts = parse_timestamp(text)
    assert ts == pd.Timestamp(text) and ts.unit == pd.Timestamp(text).unit
    assert ts.tzinfo is None


@pytest.mark.parametrize(("text", "reason"), REFUSED.items())
def test_a_refusal_is_its_reason_alone(text, reason):
    with pytest.raises(ValueError, match=reason) as caught:
        parse_timestamp(text)
    # the caller prefixes what it was reading, so the reason never restates the input
    assert not str(caught.value).startswith(repr(text))


def test_the_column_twin_reads_each_field_as_the_scalar_does():
    # one column is one clock: a year-2500 date cannot share a nanosecond column, so it is read
    # in a column of its own below
    naive = [
        t
        for t in [*ACCEPTED, *REFUSED]
        if t != "2500-01-01" and "carries a timezone" not in REFUSED.get(t, "")
    ]
    column = parse_timestamp_column(pd.Series(naive))
    assert not column.tz_aware
    for i, text in enumerate(naive):
        reason = REFUSED.get(text)
        if reason is None:
            assert column.parsed[i] == parse_timestamp(text), text
            assert not column.not_iso[i] and not column.past_nanosecond[i], text
        elif "nanosecond" in reason:
            assert column.past_nanosecond[i] and not column.not_iso[i], text
        else:
            assert column.not_iso[i] and not column.past_nanosecond[i], text
    far = parse_timestamp_column(pd.Series(["2500-01-01", "2500-01-02"]))
    assert far.parsed[0] == parse_timestamp("2500-01-01") and not far.not_iso.any()


def test_the_column_twin_reports_a_timezone_for_the_whole_column():
    assert parse_timestamp_column(
        pd.Series(["2024-01-31T09:30:00Z", "2024-02-01T09:30:00Z"])
    ).tz_aware
    with pytest.raises(ValueError, match=r"(?i)mixed timezones"):
        parse_timestamp_column(
            pd.Series(["2024-01-31T09:30:00+01:00", "2024-02-01T09:30:00+02:00"])
        )


@pytest.mark.parametrize("text", [*ACCEPTED, *REFUSED])
def test_the_dsl_bound_and_the_checklist_read_hold_the_same_rule(text):
    try:
        want = parse_timestamp(text)
    except ValueError as exc:
        want, reason = None, str(exc)
    assert as_timestamp(text) == want
    if want is not None:
        assert DataSpec(targets=["A"], start=text).start == text
    elif text.strip():  # an empty bound has its own refusal
        with pytest.raises(ValidationError) as caught:
            DataSpec(targets=["A"], start=text)
        assert caught.value.errors()[0]["msg"] == f"Value error, data.start={text!r} {reason}"


@pytest.mark.parametrize(
    "value", [None, 20240131, 1.5, True, b"2024-01-31", pd.Timestamp("2024-01-31")]
)
def test_the_checklist_reads_only_a_string_as_a_timestamp(value):
    assert as_timestamp(value) is None


def test_the_rule_lives_in_a_leaf():
    # At runtime the module imports the standard library and pandas alone; the one package
    # name it mentions is the ``BarSpacing`` annotation, under ``TYPE_CHECKING``.
    tree = ast.parse(Path(seikan.timestamps.__file__).read_text(encoding="utf-8"))

    def modules(nodes):
        return {
            alias.name if isinstance(node, ast.Import) else node.module
            for node in nodes
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in (node.names if isinstance(node, ast.Import) else [node])
        }

    typing_only = [n for n in tree.body if isinstance(n, ast.If)]
    assert modules(tree.body) == {"__future__", "fractions", "itertools", "re", "typing", "pandas"}
    assert modules(ast.walk(ast.Module(body=typing_only, type_ignores=[]))) == {"seikan.types"}
    assert modules(ast.walk(tree)) == modules(tree.body) | {"seikan.types"}


# ---- clock arithmetic ----------------------------------------------------------------------


def _spacing(timestamps: list[str]) -> tuple:
    s = bar_spacing(pd.DatetimeIndex(pd.to_datetime(timestamps, format="ISO8601")))
    return s["min_seconds"], s["median_seconds"], s["max_seconds"]


def test_bar_spacing_is_exact_in_the_index_resolution():
    # The spacing is exact in the index's own resolution. Computed on int64 NANOSECONDS it would
    # overflow wherever two consecutive bars lie more than ~292 years apart — spans an [s]/[us]
    # index (pandas ≥ 2 keeps the parsed resolution) holds without complaint: there a 1700/2024
    # pair would read −8222340873.709552 s.
    assert _spacing(["1700-01-01", "2024-01-01"]) == (10_224_403_200,) * 3
    assert _spacing(["1500-01-01", "1500-01-02", "2000-01-01"]) == (
        86400,
        7_889_227_200,
        15_778_368_000,
    )
    # whole seconds stay integers, fractions are the exact spacing correctly rounded, and an even
    # count's median is the exact midpoint of its two middle spacings
    assert _spacing(
        ["2020-01-01", "2020-01-01T23:59:59.5", "2020-01-02T23:59:59.25", "2020-01-03T23:59:59"]
    ) == (86399.5, 86399.75, 86399.75)
    assert _spacing(
        ["2020-01-01T00:00:00", "2020-01-01T00:00:01", "2020-01-01T00:00:03.000000001"]
    ) == (1, 1.5000000005, 2.000000001)
    daily = pd.date_range("2021-01-01", periods=4, freq="1D")
    for unit in ("s", "ms", "us", "ns"):
        s = bar_spacing(daily.as_unit(unit))
        assert s == {"min_seconds": 86400, "median_seconds": 86400, "max_seconds": 86400}, unit
        assert all(type(v) is int for v in s.values()), unit


def test_bar_spacing_is_null_below_two_bars():
    empty = {"min_seconds": None, "median_seconds": None, "max_seconds": None}
    assert bar_spacing(pd.DatetimeIndex([])) == empty
    assert bar_spacing(pd.to_datetime(["2021-01-01"])) == empty
