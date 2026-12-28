import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from test_lockmass_eic import acquisition

from scMM.file.trial import run_trial
from scMM.processing_graph import workflow_template
from scMM.trial_spectra import (
    _choices,
    _clicked,
    _frame_details,
    _match,
    _read_ms1,
    _signals,
    _summed_figure,
    _time_figure,
)
from scMM.workflows import ProcessingConfig


@pytest.fixture
def record(tmp_path):
    path = tmp_path / "scans.mzML"
    acquisition(path, drift=0.0)
    graph = workflow_template("cells")
    config = ProcessingConfig(
        str(path),
        str(tmp_path / "trial.h5ad"),
        [200.0],
        feature_snr=3.0,
        mz_min=145.0,
        mz_max=215.0,
        resolution=35000.0,
        ms_peak_snr_threshold=3.0,
        baseline_window=9,
        noise_window=9,
    )
    trial = run_trial(config, graph)
    return path, trial["files"][str(path)], graph


def test_linked_chromatograms(record):
    _, data, _ = record
    assert list(_choices(data))[:2] == ["tic", "r0"]
    hit = _match(data["mz"], 200.0, 10.0)
    assert hit is not None
    assert _match(data["mz"], 201.0, 10.0) is None
    selected = ["tic", "r0", f"f{hit}"]
    signals = list(_signals(data, selected))
    figure = _time_figure(data, signals, 48, window=(20, 28))
    assert {t.yaxis for t in figure.data} == {"y", "y2", "y3"}
    assert tuple(figure.layout.xaxis.range) == (20, 28)
    assert figure.layout.shapes[0].type == "path"
    custom = [t.customdata for t in figure.data]
    idx = next(i for i, t in enumerate(figure.data) if t.name == "细胞帧")
    event = {"selection": {"points": [{"curve_number": idx, "point_index": 0, "customdata": {}}]}}
    assert _clicked(event, custom) == 48
    details = _frame_details(data, signals, selected, 48)
    assert details["窗口峰顶 SNR"].iloc[-1] == data["snr"][0, hit]
    assert details["S"].iloc[-1] == data["score"][hit]
    assert details["基线"].iloc[-1] == data["q_baseline"][24, 0]
    assert details["EIC 噪声"].iloc[-1] == data["q_noise"][24, 0]
    assert _clicked({}, custom) is None
    from scMM.webapp import _matplotlib_plotly_bytes

    svg = _matplotlib_plotly_bytes(figure, file_format="svg")
    assert b"<text" in svg and b"TIC" in svg
    assert "基线".encode() not in svg and "细胞帧".encode() not in svg


def test_zoom_preserves_baseline_and_noise_context(record):
    _, data, _ = record
    hit = _match(data["mz"], 210.0, 10.0)
    _, _, baseline, noise, _ = next(_signals(data, [f"f{hit}"]))
    interval = slice(18, 27)
    clipped = dict(data, core_slice=interval)
    for name in ("frames", "eic", "noise_exclusion_mask"):
        clipped[name] = data[name][interval]
    _, _, clipped_base, clipped_noise, _ = next(_signals(clipped, [f"f{hit}"]))
    np.testing.assert_array_equal(clipped_base, baseline[interval])
    np.testing.assert_array_equal(clipped_noise, noise[interval])


def test_summed_spectrum_uses_real_peak_positions(record):
    path, data, _ = record
    fig = _summed_figure(data, 200.0, 1.0)
    curve, points = fig.data
    np.testing.assert_array_equal(points.x, data["mz"])
    np.testing.assert_allclose(points.y, np.interp(points.x, curve.x, curve.y))
    frame = _read_ms1(path, 48, 35000.0)
    assert frame[2] is not None
    assert frame[2][1].max() == pytest.approx(240.0)
    assert _read_ms1(path, 49, 35000.0) is None


def _app(path, data, graph):
    app = AppTest.from_string(
        """
import streamlit as st
from scMM.i18n import localize
from scMM.trial_spectra import render_trial_spectra
s=st.session_state
render_trial_spectra(localize(st),s.path,s.record,s.graph)
""",
        default_timeout=30,
    )
    app.session_state.path = str(path)
    app.session_state.record = data
    app.session_state.graph = graph
    return app.run()


def test_linked_views_app(record):
    path, data, graph = record
    app = _app(path, data, graph)
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    assert app.number_input(key="trial_frame").value == 48
    app.radio(key="trial_spectrum").set_value("单帧 MS1").run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 2
    app.button(key="trial_forward").click().run()
    assert app.number_input(key="trial_frame").value == 50
    app.button(key="trial_back").click().run()
    assert app.number_input(key="trial_frame").value == 48
    app.number_input(key="trial_target").set_value(210.0).run()
    assert not app.exception
    hit = _match(data["mz"], 210.0, 10.0)
    assert f"f{hit}" in app.multiselect(key="trial_signals").value
    app.slider(key="trial_slice_True").set_range(18.0, 26.0).run()
    app.button(key="trial_apply_range").click().run()
    assert not app.exception
    assert app.session_state.trial_range_request == (str(path), 36, 52)
    assert "data" not in app.session_state


def test_partial_trial_renders(record):
    path, data, graph = record
    for keys, count in [
        (("frames", "tic", "rt"), 2),
        (("spectrum_mz", "spectrum_intensity"), 1),
        (("frames", "rt", "ref_eic", "ref_mz"), 2),
        (("mz",), 0),
    ]:
        app = _app(path, {k: data[k] for k in keys}, graph)
        assert not app.exception
        assert len(app.get("plotly_chart")) == count


def test_noise_and_rejection_markers_are_aligned(record):
    _, data, _ = record
    data["height_rejected"] = np.array([4, 18, 50])
    data["ref_min_height"] = np.full_like(data["ref_eic"], 40.0)
    data["q_mz"] = np.array([np.nan, 200.0])
    assert _match(data["q_mz"], 200.0, 10.0) == 1
    signals = list(_signals(data, ["r0"]))
    figure = _time_figure(data, signals, 18, window=(8, 23), use_time=False)
    rejected = next(t for t in figure.data if t.name == "未达最低峰高")
    np.testing.assert_array_equal(rejected.x, [18])
    np.testing.assert_array_equal(rejected.customdata, [18])
    guide = next(t for t in figure.data if t.name == "最低净峰高 + 基线")
    np.testing.assert_array_equal(guide.y, data["ref_baseline"][8:24, 0] + 40.0)
