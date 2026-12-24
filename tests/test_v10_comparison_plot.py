"""Exact coordinates, comparison direction, zoom, and static export."""
import numpy as np
import pytest

from scMM.plot.spectrum_comparison import comparison_figure, spectrum_color


MZ = np.array([101., 105.5, 400., 758.5659, 800.])
SIGNAL = np.array([[0., 4., 1., 8., 7.], [2., 4., 0., 0., 8.], [6., 4., 2., 5., 0.]])
LABELS = ["Cell 1", "Cell 2", "Cell 3"]
OBSERVED = np.array([[np.nan, 105.5007, 400.0002, 758.565912345, 800.0004],
                     [100.9999, 105.4998, np.nan, np.nan, 800.0001],
                     [101.0001, 105.5003, 399.9999, 758.565899999, np.nan]])
for array in (MZ, SIGNAL, OBSERVED):
    array.setflags(write=False)


def assert_sticks(line, tips, x, y):
    np.testing.assert_array_equal(tips.x, x)
    np.testing.assert_array_equal(tips.y, y)
    np.testing.assert_array_equal(line.x[::3], x)
    np.testing.assert_array_equal(line.x[1::3], x)
    np.testing.assert_array_equal(line.y[::3], np.zeros(len(x)))
    np.testing.assert_array_equal(line.y[1::3], y)
    assert np.isnan(line.x[2::3]).all() and np.isnan(line.y[2::3]).all()
    assert not line.connectgaps and line.hoverinfo == "skip"
    assert line.legendgroup == tips.legendgroup and tips.showlegend is False
    assert tips.meta["scmm_hover_only"]


@pytest.mark.parametrize("mode", ["overlay", "stack"])
def test_exact_native_coordinates_and_missing_peaks(mode):
    observed = OBSERVED.copy()
    observed[2, 2] = np.nan  # a nonzero value with no measured position cannot be plotted
    figure = comparison_figure(MZ, SIGNAL, LABELS, mode=mode, observed_mz=observed)
    assert len(figure.data) == 6
    for row, label in enumerate(LABELS):
        line, tips = figure.data[2 * row:2 * row + 2]
        keep = np.isfinite(observed[row]) & (SIGNAL[row] != 0)
        assert_sticks(line, tips, observed[row, keep], SIGNAL[row, keep])
        assert tips.name == label and line.line.color == spectrum_color(row)
        if mode == "overlay":
            assert line.name == label
        np.testing.assert_array_equal(tips.customdata[:, 1], MZ[keep])
        assert "实测 m/z" in tips.hovertemplate and "对齐 m/z" in tips.hovertemplate


def test_mirror_only_selected_pair_and_hover_shows_positive_height():
    figure = comparison_figure(MZ, SIGNAL, LABELS, mode="mirror", observed_mz=OBSERVED, pair=(2, 0))
    assert len(figure.data) == 4
    for j, (row, sign) in enumerate(((2, 1), (0, -1))):
        keep = SIGNAL[row] > 0
        line, tips = figure.data[2 * j:2 * j + 2]
        assert_sticks(line, tips, OBSERVED[row, keep], sign * SIGNAL[row, keep])
        np.testing.assert_array_equal(tips.customdata[:, 0], SIGNAL[row, keep])
        assert line.line.color == spectrum_color(row)
        assert "customdata[0]" in tips.hovertemplate
    low, high = figure.layout.yaxis.range
    assert low == -high and high > SIGNAL.max()


@pytest.mark.parametrize("pair", [(2, 0), (0, 2), (1, 0)])
def test_difference_is_aligned_signed_and_preserves_both_operands(pair):
    a, b = pair
    figure = comparison_figure(MZ, SIGNAL, LABELS, mode="difference", observed_mz=OBSERVED,
                               pair=pair, ylabel="相对强度")
    delta = SIGNAL[a] - SIGNAL[b]
    for j, (row, keep) in enumerate(((a, delta > 0), (b, delta < 0))):
        line, tips = figure.data[2 * j:2 * j + 2]
        assert_sticks(line, tips, MZ[keep], delta[keep])
        np.testing.assert_array_equal(tips.customdata, SIGNAL[[a, b]][:, keep].T)
        assert line.line.color == spectrum_color(row)
        assert "A − B" in tips.hovertemplate and LABELS[row] in line.name
    assert "相对强度" in figure.layout.yaxis.title.text
    assert figure.data[0].line.color != figure.data[2].line.color


def test_stack_groups_share_viewport_keep_all_peaks_and_export():
    from scMM.plot.export import render_figure

    figure = comparison_figure(MZ, SIGNAL, LABELS, mode="stack", x_range=(104., 106.), ylabel="Intensity")
    assert figure.layout.xaxis.matches == figure.layout.xaxis2.matches == "x3"
    assert [item.text for item in figure.layout.annotations if item.name is None] == LABELS
    assert [item.text for item in figure.layout.annotations if item.name == "scmm_peak_label"] == ["105.50000"] * 3
    for i, axis in enumerate((figure.layout.xaxis, figure.layout.xaxis2, figure.layout.xaxis3)):
        assert axis.range == (104., 106.)
        assert axis.minallowed < 101. and axis.maxallowed > 800.
        keep = SIGNAL[i] > 0
        assert_sticks(*figure.data[i * 2:i * 2 + 2], MZ[keep], SIGNAL[i, keep])
    assert figure.layout.yaxis.range == figure.layout.yaxis3.range
    assert 4. < figure.layout.yaxis.range[1] < 8. < figure.layout.yaxis.maxallowed
    svg = render_figure(figure)
    assert b"<svg" in svg and all(svg.count(item.encode()) == 1 for item in LABELS)


def test_empty_difference_and_sparse_large_arrays():
    zero = comparison_figure([50., 100.], [[np.nan, 8.], [2., 8.]], ["x", "y"], mode="difference")
    assert all(len(t.x) == 0 for t in zero.data)
    assert zero.layout.annotations and zero.layout.yaxis.range[0] < 0
    mz = np.linspace(80., 1050., 16000)
    signal = np.arange(1, 16001, dtype=float)
    figure = comparison_figure(mz, signal[None], ["All peaks"])
    assert len(figure.data) == 2
    assert_sticks(*figure.data, mz, signal)
    assert figure.to_json()


def test_pair_colours_stay_distinct_beyond_base_palette():
    figure = comparison_figure([125., 450.], [[i, 13 - i] for i in range(13)],
                               [str(i) for i in range(13)], mode="difference", pair=(0, 12))
    assert figure.data[0].line.color != figure.data[2].line.color == spectrum_color(12)


@pytest.mark.parametrize("options", [
    {"mode": "unknown"}, {"mode": "mirror", "pair": (-1, 1)},
    {"mode": "mirror", "pair": (1, 1)}, {"mode": "difference", "pair": (0, 3)},
    {"mode": "difference", "pair": (1,)}, {"observed_mz": MZ},
    {"x_range": (100., 50.)}, {"x_range": (0., np.nan)},
])
def test_invalid_input_rejected(options):
    with pytest.raises(ValueError):
        comparison_figure(MZ, SIGNAL, LABELS, **options)


@pytest.mark.parametrize("mode", ["overlay", "mirror", "difference", "stack"])
def test_relative_shared_base_preserves_ratios_at_local_zoom(mode):
    values = np.array([[90., 45., 25.], [30., 15., 35.], [450., 200., 105.]])
    mass = np.array([100., 600., 810.])
    pair = (0, 1)
    values.setflags(write=False)
    absolute = comparison_figure(mass, values, LABELS, mode=mode, pair=pair)
    relative = comparison_figure(mass, values, LABELS, mode=mode, pair=pair,
                                 x_range=(599., 601.), relative=True)
    base = 90. if mode in ("mirror", "difference") else 450.
    assert relative.layout.meta["scmm_relative_base"] == base
    for expected, actual in zip(absolute.data[1::2], relative.data[1::2]):
        np.testing.assert_array_equal(actual.x, expected.x)
        np.testing.assert_array_equal(actual.y, expected.y / base * 100.)
        np.testing.assert_array_equal(actual.customdata[:, 0], expected.customdata[:, 0])
    if mode == "mirror":
        for fig in (absolute, relative):
            assert min(fig.layout.yaxis.tickvals) < 0
            assert all(float(label) >= 0 for label in fig.layout.yaxis.ticktext)
    if mode == "difference":
        assert np.any(relative.data[3].y < 0)


def test_sensitive_invisible_hover_and_adjacent_annotated_mass_labels():
    mz = np.array([102., 103., 165., 251., 305., 510., 612., 758., 782., 806., 970., 1100.])
    values = np.array([[8., 6., 100., 4., 10., 18., 20., 42., 21., 23., 6., 2.]])
    notes = [""] * len(mz)
    notes[7:10] = ["Demo A [MS1]", "Demo B [MS1]", "Demo C [MS1]"]
    fig = comparison_figure(mz, values, ["Cell"], annotations=notes, relative=True, label_width=1000)
    line, tips = fig.data
    assert line.line.color == "#14181D" and line.line.width < 1.5
    assert tips.marker.opacity < .01 and tips.marker.size >= 8
    assert tips.hovertext[8] == "<br>Demo B [MS1]"
    assert "%{hovertext}" in tips.hovertemplate
    assert fig.layout.xaxis.minor.ticks == "outside" and fig.layout.plot_bgcolor == "white"
    autos = [a for a in fig.layout.annotations if a.name == "scmm_peak_label"]
    assert 5 <= len(autos) <= 8
    named = sorted((a for a in autos if "Demo" in a.text), key=lambda a: a.x)
    assert [a.text.split("<br>")[0] for a in named] == notes[7:10]
    assert all(not a.captureevents for a in autos)
    assert any(s.name == "scmm_peak_leader" for s in fig.layout.shapes)
    assert fig.layout.meta["scmm_label_width"] == 1000
    np.testing.assert_array_equal(tips.x, mz)
    np.testing.assert_array_equal(tips.y, values[0])


def test_annotation_alignment_missing_values_escaping_and_empty_relative_spectrum():
    notes = [np.nan, "PE <test> & long name", None, "PC(18:1_16:0)", ""]
    fig = comparison_figure(MZ, SIGNAL, LABELS, annotations=notes, observed_mz=OBSERVED)
    assert fig.data[1].hovertext[0] == "<br>PE &lt;test&gt; &amp; long name"
    assert fig.data[1].hovertext[1] == ""
    assert fig.data[3].hovertext[0] == ""
    assert fig.data[1].x[0] == OBSERVED[0, 1]
    empty = comparison_figure(MZ, np.zeros_like(SIGNAL), LABELS, relative=True)
    assert empty.layout.meta["scmm_relative_base"] == 0.
    assert np.isfinite(empty.layout.yaxis.range).all()
    assert not any(t.x.size for t in empty.data)
    with pytest.raises(ValueError):
        comparison_figure(MZ, SIGNAL, LABELS, annotations=notes[:-1])
