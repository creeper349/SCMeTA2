from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.plot.annotation import cell_spectrum_figure, isotope_deconvolution_figure, mirror_spectrum
from scMM.plot.export import render_figure
from scMM.plot.spectrum_overview import spectrum_overview_figure, spectrum_overview_html


@pytest.fixture
def annotated():
    var = pd.DataFrame(dict(mz=[100., 101.00335], annotation=["Known", ""], isotope_parent=["", "parent"]),
                       index=["parent", "isotope"])
    return SimpleNamespace(var=var, var_names=var.index, uns={}, X=np.array([[80., 25.]]),
                           layers={"adjusted": np.array([[105., 0.]])})


@pytest.mark.parametrize("saved", [True, False])
def test_summed_labels_are_on_the_detail_and_mark_measured_masses(annotated, saved):
    profile = dict(mz=[99., 100.00015, 100.1, 100.6, 100.7, 101.00335, 101.1, 102.],
                   intensity=[0., 80., 0., 31., 0., 25., 0., 0.])
    view = cell_spectrum_figure(annotated, profile, "parent", saved=saved)
    labels = view.layout.annotations
    assert labels[0].name == "scmm_selected_mass"
    assert "100.000150" in labels[0].text and "Known" in labels[0].text
    assert any("101.00335" in a.text for a in labels)
    assert any("100.60000" in a.text for a in labels)
    assert all(t.text is None for t in view.data)
    assert view.layout.shapes[0].x0 == pytest.approx(100.00015)
    combined = spectrum_overview_figure(view)
    assert combined.layout.shapes[0].type == "rect"
    assert all((a.xref, a.yref) == ("x2", "y2") for a in combined.layout.annotations)
    assert all((s.xref, s.yref) == ("x2", "y2") for s in combined.layout.shapes[1:])
    assert [a.text for a in combined.layout.annotations] == [a.text for a in labels]
    assert {t.meta["feature_id"] for t in combined.data if t.meta} == {"parent", "isotope"}
    assert "scmm:spectrumPeak" in spectrum_overview_html(view, pick_peaks=True)
    assert b"100.000150" in render_figure(view)


def test_mirror_peak_labels_follow_sign_and_stay_inside_shared_axes():
    fig = mirror_spectrum([[180., 50.], [120., 100.]], [[87., 100.], [165., 80.]])
    upper = [a.text for a in fig.layout.annotations if a.y > 0 and a.yanchor == "bottom"]
    lower = [a.text for a in fig.layout.annotations if a.y < 0 and a.yanchor == "top"]
    assert any("120.000" in s for s in upper)
    assert any("87.000" in s for s in lower)
    assert all(fig.layout.yaxis.range[0] < a.y < fig.layout.yaxis.range[1] for a in fig.layout.annotations)
    assert all(a.y > 0 for a in mirror_spectrum([[111., 1.]], []).layout.annotations)
    assert not mirror_spectrum([], []).layout.annotations
    svg = render_figure(fig)
    assert b"120.000" in svg and b"87.000" in svg


def test_deconvolution_labels_skip_peaks_removed_by_correction(annotated):
    fig = isotope_deconvolution_figure(annotated, "adjusted", "parent", (99., 102.))
    focus = [a for a in fig.layout.annotations if a.name == "scmm_selected_mass"]
    assert len(focus) == 2 and focus[0].y > 0 > focus[1].y
    isotopes = [a for a in fig.layout.annotations if "101.00335" in a.text]
    assert len(isotopes) == 1 and isotopes[0].y > 0
    assert all(a.captureevents is False for a in fig.layout.annotations)
