import numpy as np
import pyopenms as oms
import pytest
from scipy.integrate import trapezoid

from scMM.file.io import align_frame, is_centroid_scan, sum_spec
from scMM.file.profile import FrameProfiles
from scMM.processing_graph import workflow_template
from scMM.workflows import ProcessingConfig, run_processing


TYPES = oms.SpectrumSettings.SpectrumType
SETTINGS = dict(mz_range=(199.8, 201.2), resolution_200=35000.)


def scan(mz, height, kind=TYPES.CENTROID):
    s = oms.MSSpectrum()
    s.setMSLevel(1)
    s.setType(kind)
    s.set_peaks((np.asarray(mz, dtype=float), np.asarray(height, dtype=np.float32)))
    return s


def experiment(*scans):
    exp = oms.MSExperiment()
    for spectrum in scans:
        exp.addSpectrum(spectrum)
    return exp


@pytest.mark.parametrize("shape", ["gaussian", "lorentzian", "pseudo_voigt"])
def test_centroid_shape_area_and_overlap(shape):
    conf = {"peak_shape": shape, "points_per_fwhm": 10., "radius": 4.}
    def reconstructed(mz, heights, mode="apex"):
        summed = sum_spec(experiment(scan(mz, heights)), **SETTINGS, points_per_fwhm=10.,
                          centroid_profile=dict(conf, intensity_mode=mode))
        assert summed.getType() == TYPES.PROFILE
        return summed.get_peaks()
    axis, y = reconstructed([200., 201.], [100., 25.])
    assert y.max() == 100
    assert not y[(axis > 200.1) & (axis < 200.9)].any()
    _, a = reconstructed([200., 200.003], [100., 25.], "area")
    assert trapezoid(a, axis) == pytest.approx(125., rel=1e-6)
    _, b = reconstructed([200.003], [25.])
    _, combined = reconstructed([200., 200.003, 201.], [100., 25., 25.])
    np.testing.assert_allclose(combined, y + b, rtol=2e-7)


@pytest.mark.parametrize("model,alpha", [("constant", 0), ("orbitrap", .5), ("custom", -.5)])
def test_width_uses_resolution_model(model, alpha):
    options = dict(resolution_model=model, exponent=-.5, width_factor=1.5, points_per_fwhm=20.)
    frames = FrameProfiles((399., 401.), 40000, options)
    row = next(frames.selected([(3, scan([400.], [10.]))]))
    x, y = frames.samples(*row)
    peak = np.flatnonzero(y >= 5.)
    fwhm = 400 / 40000 * 2 ** alpha * 1.5
    assert x[peak[-1]] - x[peak[0]] == pytest.approx(fwhm, rel=.06)


@pytest.mark.parametrize("method", ["centroid", "window", "linear"])
@pytest.mark.parametrize("workers", [1, 2])
def test_eic_equals_explicit_profile_with_no_centroid_shortcut(method, workers):
    raw = scan([200.002, 200.004, 201.00201], [100., 80., 30.])
    raw.setMetaValue("thermo_scan_number", 12)
    raw.setNativeID("scan=12")
    native = scan([199.99, 200., 200.01], [0., 44., 0.], TYPES.PROFILE)
    kw = dict(**SETTINGS, centroid_profile={"peak_shape": "pseudo_voigt", "eta": .4})
    exp = experiment(raw, native)
    profile = sum_spec(exp, frame_ids={0}, lockmass_factors={0: 1.00001}, **kw)
    def aligned(source, **options):
        return align_frame(source, [200., 200.5, 201.], ppm=15., extraction_method=method,
                           centroid_match="nearest", parallel_workers=workers, **kw, **options)
    observed, meta = aligned(exp, reuse_file_centroids=True, lockmass_factors={0: 1.00001},
                             raw_centroid_peaks=lambda _: pytest.fail("Native centroid shortcut"))
    expected, _ = aligned(experiment(profile, native))
    np.testing.assert_array_equal(observed, expected)
    assert observed.iloc[0, 0] > 100. and observed.iloc[0, 1] == 0.
    assert observed.iloc[1, 0] == 44.
    assert meta.attrs == {"centroid_frames": 1, "profile_frames": 1}
    assert meta.native_id.tolist() == ["scan=12", ""]
    np.testing.assert_array_equal(aligned(exp)[0], aligned(exp, lockmass_factors={0: 1., 1: 1.})[0])
    np.testing.assert_array_equal(sum_spec(exp, **kw).get_peaks()[1],
                                  sum_spec(exp, lockmass_factors={0: 1.}, **kw).get_peaks()[1])


def test_type_tags_take_priority_and_unknown_scans_use_sampling():
    assert not is_centroid_scan(scan([200., 201.], [9., 7.], TYPES.PROFILE), 35000)
    assert is_centroid_scan(scan([200., 201.], [9., 7.], TYPES.UNKNOWN), 35000)
    assert not is_centroid_scan(scan([199.99, 200., 200.01], [0., 7., 0.], TYPES.UNKNOWN), 35000)


def test_workflow_reports_failed_node_file_and_frame(tmp_path, monkeypatch):
    path = tmp_path / "source.mzML"
    oms.MzMLFile().store(str(path), experiment(scan([200.], [10.])))
    def fail(*args):
        raise RuntimeError("test reconstruction failure")
    monkeypatch.setattr(FrameProfiles, "_reconstruct", fail)
    config = ProcessingConfig(str(path), str(tmp_path / "out.h5ad"), [200.], mz_min=199., mz_max=201.)
    with pytest.raises(RuntimeError, match="test reconstruction failure") as caught:
        run_processing(config, workflow=workflow_template("cells"))
    if hasattr(caught.value, "add_note"):
        detail = " ".join(caught.value.__notes__)
        assert "reference_eic" in detail and "frame_id=0" in detail and str(path) in detail
