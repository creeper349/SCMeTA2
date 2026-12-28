"""Regression checks for the optimization dashboard and full workflow sweeps."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_lockmass_eic import acquisition
from test_trial_metrics import panel, record  # noqa: F401

from scMM.plot import trial as plots
from scMM.processing_graph import workflow_template
from scMM.trial_compare import (
    compare,
    control_changes,
    control_limits,
    current_value,
    grid_values,
    method_for_row,
    rerun,
    scan_default,
    scan_nodes,
)
from scMM.trial_metrics import aggregate_grid, evaluate, score_curves, sweep
from scMM.webapp import _matplotlib_plotly_bytes


def trial_graph():
    graph = workflow_template("cells")
    graph["parameters"] = dict(
        reference_mz=[200.0],
        mz_min=198.0,
        mz_max=212.0,
        resolution=35000.0,
        cell_threshold=3.0,
        ms_peak_snr_threshold=0.0,
        prominence_ratio=0.01,
        baseline_window=9,
        noise_window=11,
        feature_snr=3.0,
        reference_snr_threshold=3.0,
        max_zero_fraction=0.995,
        feature_enrichment_min=0.1,
    )
    return graph


def test_variable_ranges_and_upstream_settings():
    assert grid_values("0:0.2:0.005,0.1", -1, 1) == [round(v / 200, 3) for v in range(41)]
    for invalid in ("0:1:0", "1:0:1", "0:nan:3", "0:1:.0001", "inf"):
        with pytest.raises(ValueError):
            grid_values(invalid, -1, 1)
    graph = trial_graph()
    controls = scan_nodes(graph)
    assert len(controls["ppm_tol"]) == 2
    for field in ("multiplier", "height", "quantile", "cell_threshold", "reference_snr_threshold", "ppm_tol"):
        node = controls[field][0]
        row = pd.Series(dict(snr=3.0, min_score=0.1, max_zero=0.995, **{field: 0.25}))
        changed = method_for_row(graph, row, field, node)
        assert current_value(changed, field, node) == 0.25
        assert changed != graph


def test_control_plateau_expands_scan_without_changing_quantification(record, panel):  # noqa: F811
    settings = (3.0, 0.5, 0.1)
    record["snr"][:] = 0
    record["snr"][:, 1] = [50.0, 16.8, 1.0, 0.0]
    record["snr"][:, 3] = [8.36, 0.0, 99.0, np.nan]
    record["intensity"] = np.nan_to_num(record["snr"])
    record["score"][[1, 3]] = [0.2773, 0.6359]
    files = {"GW": record}
    old = sweep(files, panel, 10, [2, 3, 8], [0.5], [0, 0.1, 0.2])
    assert old.bg_hits.eq(1).all() and old.cell_hits.eq(1).all()
    limits = control_limits(files, panel, 10, settings)
    assert limits["min_score"] == {("GW", "cell"): 0.6359, ("GW", "background"): 0.2773}
    assert limits["snr"] == {("GW", "cell"): 8.36, ("GW", "background"): 16.8}
    assert limits["max_zero"] == {("GW", "cell"): 0.5, ("GW", "background"): 1 / 3}
    for dimensions in (1, 2, 3):
        axes = [grid_values(scan_default(k, limits[k], dimensions), -1, 1000) for k in ("snr", "min_score")]
        for snr, scores in ((axes[0], [0.1]), ([3], axes[1])):
            new = sweep(files, panel, 10, sorted({3, *snr}), [0.5], sorted({0.1, *scores}))
            assert new.bg_hits.nunique() == new.cell_hits.nunique() == 2
            for row in new.itertuples():
                assert row.bg_hits == int(row.snr <= 16.8 and row.min_score <= 0.2773)
                assert row.cell_hits == int(row.snr <= 8.36 and row.min_score <= 0.6359)
    assert not any(control_limits(files, [], 10, settings).values())
    other = deepcopy(record)
    other["score"][:] = 0.15
    other["snr"] *= 0.5
    limits = control_limits({"other": other, **files}, panel, 10, settings)
    assert limits["min_score"]["other", "cell"] == 0.15
    assert max(grid_values(scan_default("min_score", limits["min_score"]), -1, 1)) > 0.6359


def test_snr_limit_uses_valid_event_count_and_confirmed_hits(record, panel):  # noqa: F811
    # 402 valid confirmed cells with a 0.995 zero limit require three detections.
    record["snr"] = np.zeros((405, 8))
    record["snr"][0, :] = np.nan
    record["snr"][1:4, 1] = [50, 20, 17]
    record["snr"][1:4, 3] = [9, 20, 50]
    record["intensity"] = np.nan_to_num(record["snr"])
    record["confirmed"] = np.ones(405, bool)
    record["confirmed"][2:4] = False
    files = {"test": record}
    limits = control_limits(files, panel, 10, (3, 0.995, 0.1))
    assert not limits["snr"]
    record["snr"][4:6, 1] = [14, 15]
    record["snr"][4:6, 3] = [12, 14]
    record["intensity"] = np.nan_to_num(record["snr"])
    limits = control_limits(files, panel, 10, (3, 0.995, 0.1))
    assert limits["snr"]["test", "background"] == 14
    assert limits["snr"]["test", "cell"] == 9
    limits = control_limits(files, panel, 10, (3, 1.0, 0.1))
    assert limits["snr"]["test", "background"] == 50
    assert limits["snr"]["test", "cell"] == 14


def test_fast_comparison_matches_evaluation_and_export(record, panel):  # noqa: F811
    trial = {"files": {"a": record, "b": deepcopy(record)}}
    graph = trial_graph()
    grid, skipped = compare(
        {"graph": graph},
        trial,
        panel,
        10.0,
        {},
        3,
        dict(snr=[3.0, 5.0], max_zero=[0.995], min_score=[0, 0.1]),
        "snr",
        None,
        False,
        None,
    )
    assert not skipped
    pooled = aggregate_grid(grid, "pooled")
    assert len(pooled) == 4
    a = evaluate(record, panel, 10.0, (3.0, 0.995, 0.1))
    b = evaluate(record, panel, 10.0, (3.0, 0.995, 0))
    assert pooled.iloc[1].features == 2 * a["summary"]["features"]
    changes = control_changes(a, b)
    assert changes.B.sum() == b["summary"]["discoveries"]
    metrics = score_curves(a["ions"])
    charts = [
        plots.curve(pooled.iloc[:2], "min_score", ["median"], 0.1, 0),
        plots.curve(pooled.iloc[:2], "min_score", ["bg_rate", "cell_rate"], 0.1, 0),
        plots.control_distribution(a["ions"], 0.1, 0),
        plots.tradeoff(pooled),
        plots.discrimination(metrics, 0.1),
        plots.discrimination(metrics, 0.1, True),
        plots.parameter_heatmap(pooled, "snr", "min_score", "median", 1),
    ]
    no_band = plots.curve(pooled.iloc[:2], "min_score", ["median"], 0.1, 0, show_iqr=False)
    assert len(no_band.data) == 1
    np.testing.assert_array_equal(charts[0].data[-1].y, no_band.data[-1].y)
    for plot in charts:
        svg = _matplotlib_plotly_bytes(plot, file_format="svg", font_family="DejaVu Sans")
        assert b"<svg" in svg and b"<text" in svg
        assert not any("\u4e00" <= char <= "\u9fff" for char in svg.decode())


def test_complete_cell_parameter_scan_reuses_graph(tmp_path):
    p = tmp_path / "signal.mzML"
    acquisition(p, drift=0)
    graph = trial_graph()
    snapshot = dict(paths=(str(p),), assets={}, ranges={}, graph=graph)
    initial = rerun(snapshot, graph, lambda *_: None)
    files = initial["files"]
    files[str(p)]["polarity"] = "+"
    controls = [dict(name="reference", mz=200.0, polarity="-", role="cell")]
    detail, skipped = compare(
        snapshot,
        initial,
        controls,
        10.0,
        {},
        3,
        dict(cell_threshold=[3.0, 4.0]),
        "cell_threshold",
        "cells",
        False,
        lambda *_: None,
    )
    assert not skipped and list(detail.cell_threshold) == [3.0, 4.0]
    assert list(detail.cells) == [1, 1] and detail.cell_total.eq(0).all()
    assert not list(tmp_path.glob("*.h5ad"))


def test_compare_views_and_persistence(tmp_path):
    p = tmp_path / "test.mzML"
    acquisition(p, drift=0)
    app = AppTest.from_string(
        """
import streamlit as st
from scMM.webapp import _state, page_optimization
_state(st)
page_optimization()
""",
        default_timeout=45,
    ).run()
    app.text_area(key="trial_paths").set_value(str(p)).run()
    app.file_uploader(key="trial_workflow_upload_config").set_value(
        ("test.json", json.dumps(trial_graph()).encode(), "application/json")
    ).run()
    app.button(key="workflow_load_config").click().run()
    app.button(key="trial_run").click().run()
    app.radio(key="trial_view").set_value("参数比较").run()
    app.button(key="trial_compare").click().run()
    assert not app.exception and not app.error
    draft = app.session_state.trial_draft
    assert len(draft.grid) == 41
    app.text_input(key="trial_scan_1_0_min_score_None").set_value("0:0.1:0.05").run()
    assert app.text_input(key="trial_scan_1_0_min_score_None").value == "0:0.1:0.05"
    app.button(key="trial_scan_1_0_reset").click().run()
    assert app.text_input(key="trial_scan_1_0_min_score_None").value == "0:0.2:0.005"
    app.select_slider(key="trial_choice_1").set_value(17).run()
    assert draft.setting == 17 and draft.grid.iloc[16].min_score == 0.08
    app.radio(key="trial_view").set_value("试算质控").run()
    app.radio(key="trial_view").set_value("参数比较").run()
    assert app.select_slider(key="trial_choice_1").value == 17
    for section in ("变化明细", "按文件统计", "独立验证", "ROC / PR"):
        app.radio(key="trial_1_panels").set_value(section).run()
        assert not app.exception and not app.error
    app.radio(key="trial_scan_mode").set_value("双参数热图").run()
    app.selectbox(key="trial_scan_1_1_x").set_value("max_zero").run()
    app.button(key="trial_compare").click().run()
    assert not app.exception and not app.error
    assert len(draft.grid) == 54
    app.radio(key="trial_view").set_value("试算质控").run()
    app.radio(key="trial_view").set_value("参数比较").run()
    assert app.selectbox(key="trial_scan_1_1_x").value == "max_zero"
    app.button(key="trial_use_grid").click().run()
    assert not app.exception and not app.error
    app.radio(key="trial_view").set_value("参数比较").run()
    app.radio(key="trial_scan_mode").set_value("完整流程 A/B").run()
    assert not app.exception and not app.error
    assert "baseline" in draft
    assert app.session_state.data is None
