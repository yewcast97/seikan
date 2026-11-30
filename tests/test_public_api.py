"""The documented public surface — ``import seikan`` and every name ``seikan.__all__`` promises —
exercised as a caller would use it, so a name the facade drops or misroutes fails here rather
than in someone else's code."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import seikan
from seikan.api import _sufficiency
from seikan.data.strict_csv import DataError
from tests._helpers import bars, lt


def test_package_surface_runs_a_thesis_end_to_end(tmp_path):
    closes = (100 + np.random.RandomState(0).randn(300).cumsum()).tolist()
    px = bars(tmp_path / "px.csv", closes)
    doc = {
        "name": "surface",
        "data": {"targets": ["px"]},
        "entry": {
            "type": "threshold",
            "left": {"type": "field", "column": "close"},
            "op": "<",
            "right": {"type": "ema", "window": 10, "input": {"type": "field", "column": "close"}},
        },
        "params": {"horizon": [3, 8]},
    }
    thesis = seikan.Thesis.model_validate(doc)
    files = seikan.resolve_data_files(thesis, {"px": str(px)})
    assert isinstance(files, seikan.DataFiles)
    md = seikan.load_market_data(thesis.data, files)
    assert isinstance(md, seikan.MarketData)
    result = seikan.run_event_study(thesis, md)
    assert isinstance(result, seikan.EventStudyResult)
    assert len(result.summary["cells"]) == 2 == result.summary["n_cells_declared"]
    listing = seikan.list_firings(thesis, md)
    assert isinstance(listing, seikan.FiringListing)
    assert len(listing.firing_mask.columns) == 1
    payload = seikan.serialize_result(result)
    assert payload["name"] == "surface" and set(payload["summary"]) == set(result.summary)
    assert len(seikan.canonical_dsl_hash(doc)) == 64
    assert seikan.__version__ and set(seikan.__all__) >= {
        "run_event_study",
        "list_firings",
        "canonical_dsl_hash",
        "load_market_data",
        "resolve_data_files",
    }


def test_a_result_repr_counts_its_censored_observations(tmp_path):
    # The repr is grid facts only. Its last count is every censored observation, whatever the
    # reason — `is_censored`, not the right-censored ("open") rows alone.
    px = bars(tmp_path / "px.csv", [100.0 - i for i in range(40)])
    thesis = seikan.Thesis.model_validate(
        {"name": "falling", "data": {"targets": ["px"]}, "entry": lt(1e9), "params": {"horizon": 5}}
    )
    md = seikan.load_market_data(thesis.data, seikan.resolve_data_files(thesis, {"px": str(px)}))
    result = seikan.run_event_study(thesis, md)
    n_censored = int(result.observations["is_censored"].sum())
    assert n_censored == 5  # the last five anchor bars' windows run past the data end
    assert repr(result) == (
        f"EventStudyResult(name='falling', cells_declared=1, "
        f"observations={len(result.observations)}, censored=5)"
    )


def test_list_firings_expands_shared_axes(tmp_path):
    closes = (100 + np.random.RandomState(1).randn(200).cumsum()).tolist()
    px = bars(tmp_path / "px.csv", closes)
    doc = {
        "name": "shared",
        "data": {"targets": ["px"]},
        "axes": {"N": [20, 60]},
        "entry": {
            "type": "threshold",
            "left": {"type": "ema", "window": {"axis": "N"}, "input": {"type": "field"}},
            "op": ">",
            "right": {
                "type": "rolling_agg",
                "window": {"axis": "N"},
                "agg": "mean",
                "input": {"type": "field"},
            },
        },
        "params": {"horizon": 5},
    }
    thesis = seikan.Thesis.model_validate(doc)
    md = seikan.load_market_data(thesis.data, seikan.resolve_data_files(thesis, {"px": str(px)}))
    listing = seikan.list_firings(thesis, md)
    assert list(listing.firing_mask.columns) == ["firing[N=20]", "firing[N=60]"]
    assert list(listing.root_series.columns) == [
        "ema(close,20)",
        "rolling_agg(close,20,mean)",
        "ema(close,60)",
        "rolling_agg(close,60,mean)",
    ]


def test_a_load_answers_one_data_declaration(tmp_path):
    # A MarketData holds feeds ALIGNED under the declaration it was loaded with: a lag-0 load
    # handed to a thesis declaring a 1-day lag would read the feed a bar early (+100% where the
    # declared lag measures 0%). Both entry points refuse a load of another declaration; a thesis
    # declaring the same data shares the load, whatever else it asks.
    px = bars(tmp_path / "px.csv", [100.0 + i for i in range(40)])
    feed = tmp_path / "f.csv"
    idx = pd.date_range("2021-01-01", periods=40, freq="1D", name="datetime")
    pd.DataFrame({"f": np.arange(40.0)}, index=idx).to_csv(feed)

    def thesis(lag, cut):
        return seikan.Thesis.model_validate(
            {
                "name": "lagged",
                "data": {"targets": ["px"], "external": {"f": {"lag": lag}}},
                "entry": {
                    "type": "threshold",
                    "left": {"type": "external", "name": "f"},
                    "op": ">",
                    "right": {"type": "constant", "value": cut},
                },
            }
        )

    loaded = thesis(0, 10.0)
    files = seikan.resolve_data_files(loaded, {"px": str(px), "f": str(feed)})
    md = seikan.load_market_data(loaded.data, files)
    late = thesis("1D", 10.0)
    for call in (seikan.run_event_study, seikan.list_firings):
        with pytest.raises(ValueError, match="another data declaration"):
            call(late, md)
    same = thesis(0, 20.0)
    assert seikan.run_event_study(same, md).summary["cells"]
    assert seikan.list_firings(same, md).firing_mask.to_numpy().any()
    # the load keeps its own copy of the declaration: a mutation of the thesis after the load
    # (its models are frozen only shallowly) cannot make the two agree
    loaded.data.external["f"] = late.data.external["f"]
    with pytest.raises(ValueError, match="another data declaration"):
        seikan.run_event_study(loaded, md)


def test_a_load_refuses_bindings_that_do_not_answer_its_declaration(tmp_path):
    # Both entry points compare the declaration a load is stamped with (``MarketData.spec``), so
    # the load must be of exactly what that declaration names. Bindings resolved for an A-only
    # thesis, loaded under the A + B declaration, would read A alone stamped as A + B, and the
    # A + B thesis's one cell would be met on A's +0.23% mean where the honest load (B at −0.28%)
    # leaves it unmet. The loader refuses before a file is read — the A path names no file, so a
    # read would raise its DataError instead.
    a = bars(tmp_path / "A.csv", [100.0 + 0.25 * i for i in range(80)])
    b = bars(tmp_path / "B.csv", [100.0 - 0.25 * i for i in range(80)])
    a_only, both = (
        seikan.Thesis.model_validate(
            {"name": "ab", "data": {"targets": targets}, "entry": lt(1e9), "params": {"horizon": 1}}
        )
        for targets in (["A"], ["A", "B"])
    )
    unread = seikan.resolve_data_files(a_only, {"A": str(tmp_path / "absent.csv")})
    with pytest.raises(ValueError, match=r"targets missing \['B'\]"):
        seikan.load_market_data(both.data, unread)
    # bindings that answer the declaration load its targets in its order, whatever order they
    # list them in
    md = seikan.load_market_data(both.data, seikan.DataFiles(targets={"B": str(b), "A": str(a)}))
    assert md.targets == ["A", "B"]
    by_target = seikan.run_event_study(both, md).summary["cells"][0]["by_target"]
    assert list(by_target) == ["A", "B"] and by_target["B"]["mean_ret"] < 0


def test_a_load_refuses_feed_bindings_that_do_not_answer_its_declaration(tmp_path):
    # A hand-built ``DataFiles`` is held to the declaration's feeds the same way: a feed the
    # declaration lacks, a declared feed left unbound, or a per-target feed's map short of a
    # member is refused — never loaded silently, never a ``KeyError`` deep in the load.
    targets = {
        name: str(bars(tmp_path / f"{name}.csv", [100.0 + i for i in range(40)])) for name in "AB"
    }
    feed = tmp_path / "f.csv"
    idx = pd.date_range("2021-01-01", periods=40, freq="1D", name="datetime")
    pd.DataFrame({"f": np.arange(40.0)}, index=idx).to_csv(feed)

    def declared(external):
        reads_f = {"type": "external", "name": "f"} if external else {"type": "field"}
        entry = {**lt(0), "left": reads_f}
        return seikan.Thesis.model_validate(
            {"name": "feeds", "data": {"targets": ["A", "B"], "external": external}, "entry": entry}
        ).data

    shared, per_target = declared({"f": {}}), declared({"f": {"per_target": True}})
    f = str(feed)
    for spec, feeds, refusal in (
        (declared({}), {"f": f}, r"feeds unknown \['f'\]"),
        (shared, {}, r"feeds missing \['f'\]"),
        (shared, {"f": {"A": f, "B": f}}, r"'f' is declared shared"),
        (per_target, {"f": f}, r"'f' is declared per_target but its path binding is the single"),
        (per_target, {"f": {"A": f}}, r"'f' is declared per_target .*missing \['B'\]"),
        (per_target, {"f": {"A": f, "B": f, "C": f}}, r"declared per_target .*unknown \['C'\]"),
    ):
        with pytest.raises(ValueError, match=refusal):
            seikan.load_market_data(spec, seikan.DataFiles(targets=targets, feeds=feeds))
    for spec, feeds in ((shared, {"f": f}), (per_target, {"f": {"B": f, "A": f}})):
        md = seikan.load_market_data(spec, seikan.DataFiles(targets=targets, feeds=feeds))
        assert md.targets == ["A", "B"] and "f" in md.externals


def test_a_basket_refuses_one_series_under_two_members(tmp_path):
    # A basket's members are distinct series. Two members that read the same file bytes and the
    # same column — a bound column read as a header, so `x` and `X` are one — would count one
    # series twice in every cross-section and in the pooled panel: both entry points refuse it as
    # a DataError (the CLI's exit 2). Two columns of one file are two series. A hand-built
    # MarketData carries no report to compare, and is its builder's claim.
    idx = pd.date_range("2021-01-01", periods=60, freq="1D")
    wide = pd.DataFrame(
        {"x": np.linspace(100.0, 130.0, 60), "y": np.linspace(100.0, 90.0, 60)}, index=idx
    )
    wide.index.name = "datetime"
    wide.to_csv(tmp_path / "wide.csv")
    thesis = seikan.Thesis.model_validate(
        {
            "name": "wide",
            "target_mode": "basket",
            "data": {"targets": ["P", "Q"]},
            "entry": lt(1e9),
            "params": {"horizon": 1},
        }
    )
    paths = {"P": str(tmp_path / "wide.csv"), "Q": str(tmp_path / "wide.csv")}

    def loaded(columns: dict[str, str]) -> seikan.MarketData:
        return seikan.load_market_data(
            thesis.data, seikan.resolve_data_files(thesis, paths, columns)
        )

    for columns in ({"P": "x", "Q": "x"}, {"P": "x", "Q": "X"}):
        md = loaded(columns)
        for call in (seikan.run_event_study, seikan.list_firings):
            with pytest.raises(DataError, match="'Q' and 'P'") as refused:
                call(thesis, md)
            report = refused.value.data_report
            assert [issue["code"] for issue in report["errors"]] == ["duplicate_member"]
            assert report["ok"] is False and md.data_report["ok"] is True  # the load's is unwritten
    two = loaded({"P": "x", "Q": "y"})
    assert seikan.run_event_study(thesis, two).summary["cells"][0]["pooled"]["n"] == 116
    assert seikan.list_firings(thesis, two).firing_mask.to_numpy().all()
    hand_built = dataclasses.replace(loaded({"P": "x", "Q": "x"}), data_report=None)
    assert seikan.run_event_study(thesis, hand_built).summary["cells"][0]["pooled"]["n"] == 116


# ---- the sufficiency floor (what ``run_event_study`` refuses or warns of before measuring) ---


def test_sufficiency_refuses_when_no_observation_can_close():
    errors, warnings = _sufficiency(10, [5, 20])  # needs 20 + 1 + 1 = 22 bars
    assert errors and errors[0]["code"] == "insufficient_joined_index"
    assert not warnings


def test_sufficiency_warns_when_barely_enough():
    errors, warnings = _sufficiency(25, 20)  # 4 closable bars < 8
    assert not errors
    assert warnings and warnings[0]["code"] == "barely_sufficient"


def test_sufficiency_ok_on_ample_data():
    errors, warnings = _sufficiency(500, [5, 20])
    assert not errors and not warnings
