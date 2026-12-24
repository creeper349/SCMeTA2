"""Regression coverage for the processed spectrum tab and its session-local curve."""
import numpy as np

from scMM.plot.diagnostics import cached_spectrum_curve, spectrum_curve


def test_preview_curve_cache_uses_every_sample_and_marker():
    mz = np.arange(350_000, dtype=float)
    intensity = np.sin(mz)
    markers = np.array([1234.25, 18_063.75])
    state = {}

    def check(points):
        actual = cached_spectrum_curve(state, mz, intensity, points, markers)
        reference = spectrum_curve(mz, intensity, points, markers)
        for got, expected in zip(actual, reference):
            assert got.tobytes() == expected.tobytes()
            assert not got.flags.writeable
        return actual

    original = check(1000)
    assert cached_spectrum_curve(state, mz.copy(), intensity.copy(), 1000, markers.copy()) is original
    assert cached_spectrum_curve({}, mz, intensity, 1000, markers) is not original
    intensity[18_063] = 1e8
    changed = check(1000)
    assert changed is not original
    mz[18_063] += 0.25
    shifted = check(1000)
    assert shifted is not changed
    markers[0] += 0.25
    marked = check(1000)
    assert marked is not shifted
    assert check(1001) is not marked
    assert len(state) == 1


def test_preview_oversize_curve_not_retained():
    state = {}
    cached_spectrum_curve(state, [1., 2.], [2., 3.], 1000)
    assert len(state) == 1
    x, y = cached_spectrum_curve(state, [1., 2.], [2., 3.], 1000, np.linspace(1, 2, 270_000))
    assert len(x) == len(y) == 270_000
    assert not state


def test_processed_tab_defers_plot_but_keeps_settings_and_downloads():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
import numpy as np
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_preview
_state(st)
if st.session_state.data is None:
    st.session_state.data = CyESIData(X=np.ones((1, 1)), uns={"summed_spectra": {"sample": {
        "mz": [100., 101., 102.], "intensity": [1., 3., 2.],
        "candidate_mz": [100.125], "retained_feature_mz": [101.],
    }}})
page_preview()
""", default_timeout=45).run()
    assert not app.exception
    assert "_preview_spectrum_curve" not in app.session_state
    assert any(widget.proto.label == "下载叠加谱（CSV）" for widget in app.get("download_button"))
    label = "处理后叠加谱 / 特征"
    app.session_state["preview_view"] = label
    app.run()
    assert not app.exception
    assert app.button(key="processed_summed_spectrum_export_open")
    next(item for item in app.checkbox if item.label == "标记候选峰").check().run()
    x, y = app.session_state["_preview_spectrum_curve"][1]
    assert 100.125 in x
    assert y[x == 100.125].item() == 1.25
    app.session_state["preview_view"] = "TIC / EIC"
    app.run()
    assert not app.exception
    assert not any(b.key == "processed_summed_spectrum_export_open" for b in app.button)
    app.session_state["preview_view"] = label
    app.run()
    assert not app.exception
    assert next(item for item in app.checkbox if item.label == "标记候选峰").value
    assert any("最终特征表" in h.value for h in app.subheader)
