import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scMM.plot.cell_spectrum import cell_spectrum_figure, redraw_cell_spectrum


def test_sticks_focus_keeps_complete_scan_and_base_peak():
    mz, raw = np.array([400., 760.5851, 760.96, 814.7]), np.array([400., 8., 1., 22.])
    labels = ["<example>", "PC 34:1 [MS1]", "", ""]
    fig = cell_spectrum_figure(mz, raw, selected=1, annotations=labels)
    curve, tips = fig.data
    np.testing.assert_array_equal(curve.x[::3], mz)
    np.testing.assert_array_equal(curve.x[1::3], mz)
    assert np.isnan(curve.x[2::3]).all() and np.isnan(curve.y[2::3]).all()
    np.testing.assert_array_equal(tips.customdata, raw)
    np.testing.assert_array_equal(tips.y, [100., 2., .25, 5.5])
    assert tips.text[0] == "&lt;example&gt;"
    np.testing.assert_allclose(fig.layout.xaxis.range, [760.0851, 761.0851])
    assert fig.layout.xaxis.minallowed < 400 < 814.7 < fig.layout.xaxis.maxallowed
    assert 2 < fig.layout.yaxis.range[1] < 3 < 100 < fig.layout.yaxis.maxallowed
    assert fig.layout.shapes[0].x0 == fig.layout.shapes[0].x1 == mz[1]
    assert "PC 34:1 [MS1]" in fig.layout.annotations[0].text
    assert fig.layout.annotations[0].x == mz[1]


def test_profile_uses_raw_curve_instead_of_joining_centroids():
    masses, values = np.array([100., 100.1, 100.2, 101.]), np.array([5., 35., 7., 13.])
    fig = cell_spectrum_figure([100.05, 101.], [50., 15.], profile_mz=masses,
                               profile_intensity=values, sticks=False, relative=False)
    curve, tips = fig.data
    assert not fig.layout.meta["sticks"]
    np.testing.assert_array_equal(curve.x, masses)
    np.testing.assert_array_equal(curve.y, values)
    np.testing.assert_allclose(tips.y, [20., 13.])
    fallback = cell_spectrum_figure([99., 100.], [0., 0.], selected=-1, sticks=False)
    assert fallback.layout.meta["sticks"] and fallback.layout.meta["selected"] is None
    assert np.isfinite(fallback.layout.yaxis.range).all()
    assert redraw_cell_spectrum(fallback, file_format="png", dpi=90).startswith(b"\x89PNG")


@pytest.mark.parametrize("sticks", [True, False])
def test_export_focused_peak_stays_labelled_and_editable(sticks):
    from scMM.webapp import _matplotlib_plotly_bytes

    fig = cell_spectrum_figure([200., 300.], [90., 20.], selected=1,
                               annotations=["other", "PC 32:0 [手动]"], sticks=sticks,
                               profile_mz=[200., 299.8, 300., 300.1], profile_intensity=[50., 0., 8., 0.])
    svg = _matplotlib_plotly_bytes(fig, redraw=redraw_cell_spectrum, file_format="svg",
                                   title="MS1 scan 41", line_color="#2b67ca", width=6., height=4.)
    texts = [e.text for e in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")]
    assert "MS1 scan 41" in texts and "m/z 300.000000" in texts
    assert "PC 32:0 [Manual]" in texts and "other" not in texts
    assert "Relative intensity (%)" in texts and b"#2b67ca" in svg
