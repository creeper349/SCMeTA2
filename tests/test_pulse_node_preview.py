from pathlib import Path

import numpy as np
import pandas as pd

from scMM.file.data import CyESIData
from scMM.file.eic import extraction_preview
from scMM.file.graph_processing import MassAxis, Traces, Windows, _preview
from scMM.processing_graph import config_json, workflow_template
from scMM.workflow_ui import _node_eic_figure, _saved_pulse_preview


def _pulse_data(rt, ranges, peaks, confirmed):
    source = Path("example.raw")
    values = np.zeros(len(rt))
    values[peaks] = np.arange(1, len(peaks) + 1) * 100
    data = pd.DataFrame({200.: values}, index=30 + 2 * np.arange(len(rt)))
    meta = pd.DataFrame({"rt": rt}, index=data.index)
    traces = Traces(MassAxis(np.array([200.]), "reference"), {source: data}, {source: meta}, 5., None)
    labels = np.zeros(len(rt), dtype=int)
    for i, (start, stop) in enumerate(ranges, 1):
        labels[start:stop+1] = i
    detection = dict(window_ranges=ranges, peak_frames=np.array(peaks, int), reference_indices=np.array([0]),
                     reference_confirmed=np.array(confirmed, bool), cell_mask=labels > 0, labeled_mask=labels,
                     kept_columns=pd.Series([True]))
    return Windows(traces, np.array([200.]), "union", {source: detection})


def test_pulse_preview_confirmed_ranges_survive_save_and_restore(tmp_path):
    rt = [60, 120, 180, 240, 300, 360, 480, 540, 600, 660]
    windows = _pulse_data(rt, [(1, 2), (3, 3), (5, 5), (6, 8)], [1, 3, 5, 7], [True, False, True, True])
    source, detection = next(iter(windows.detected.items()))
    eic = extraction_preview(windows.eic.frames[source], rt, detection, source)
    windows.detected[Path("second.raw")] = dict(reference_confirmed=np.array([True]))
    result = CyESIData(X=np.ones((4, 1)), uns=dict(workflow_preview={"cells": _preview(windows)},
                       eic_preview=eic, processing_workflow=config_json(workflow_template("cells"))))
    stored = CyESIData.read(result.save(tmp_path / "pulses.h5ad"))
    preview = stored.uns["workflow_preview"]["cells"]
    assert preview["count"] == 4 and len(preview["confirmed_rt"]) == 3
    expected = [[1.5, 3.5], [5.5, 7], [7, 10.5]]
    fig = _node_eic_figure(preview)
    np.testing.assert_allclose(fig.layout.meta["scmm_cell_windows"], expected)
    assert all(shape.yref == "y domain" for shape in fig.layout.shapes)
    assert [s.x0 for s in fig.layout.shapes if s.type == "line"] == [7.]
    np.testing.assert_array_equal(fig.data[-1].customdata, [32, 40, 44])
    np.testing.assert_array_equal(fig.data[-1].x, [2, 6, 9])
    np.testing.assert_array_equal(fig.data[-1].y, [100, 300, 400])
    assert fig.layout.xaxis.range == (1, 11)
    assert fig.layout.yaxis.range == (0, 432.)
    assert fig.layout.xaxis.automargin and fig.layout.yaxis.automargin
    assert fig.layout.yaxis.minallowed == 0 and fig.layout.yaxis.maxallowed == 432.
    # Prior H5ADs only recorded confirmation times in the workflow preview.
    old = {key: preview[key] for key in ("confirmed_rt", "count", "curves", "source")}
    restored = _saved_pulse_preview(stored, "cells", old)
    np.testing.assert_allclose(_node_eic_figure(restored).layout.meta["scmm_cell_windows"], expected)
    other = _saved_pulse_preview(stored, "other-branch", old)
    assert other is old
    fallback = _node_eic_figure(other)
    assert fallback.layout.shapes[0].yref == "y domain"
    assert fallback.layout.xaxis.range == (1, 11)


def test_pulse_preview_preserves_adjacent_peaks_and_clips_at_twenty_minutes():
    windows = _pulse_data(np.arange(1210.), [(2, 2), (3, 3), (1199, 1202), (1205, 1206)],
                          [2, 3, 1200, 1206], [True] * 4)
    preview = _preview(windows)
    figure = _node_eic_figure(preview)
    assert len(figure.data[0].y) == 1201
    np.testing.assert_array_equal(figure.data[-1].y, [100., 200., 300.])
    np.testing.assert_allclose(np.array(figure.layout.meta["scmm_cell_windows"]) * 60.,
                               [[1.5, 2.5], [2.5, 3.5], [1198.5, 1200.]])


def test_pulse_preview_no_confirmed_cell_or_ambiguous_time():
    failed = _preview(_pulse_data([0, 1, 2], [(1, 1)], [1], [False]))
    fig = _node_eic_figure(failed)
    assert not fig.layout.shapes and len(fig.data) == 1
    ambiguous = _preview(_pulse_data([5, 5, 5], [(1, 1)], [1], [True]))
    fig = _node_eic_figure(ambiguous)
    np.testing.assert_array_equal(fig.data[0].x, [30, 32, 34])
    np.testing.assert_allclose(fig.layout.meta["scmm_cell_windows"], [[31., 33.]])
