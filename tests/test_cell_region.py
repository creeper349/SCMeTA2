import numpy as np
import pandas as pd
import pytest

from scMM.file._acceleration import native_kernels
from scMM.file.data import CyESIData
from scMM.file.graph_logic import combine_detections
from scMM.util.peak import detect_cell_windows, find_cell_peaks


@pytest.fixture(params=["python", "native"])
def backend(request):
    if request.param == "native":
        try:
            native_kernels("native")
        except RuntimeError as error:
            pytest.skip(str(error))
    return request.param


def pulses():
    data = pd.DataFrame(0., index=range(65), columns=[760., 874., 848.])
    data.iloc[30:33] = [[1000, 10, 70], [800, 80, 14], [230, 100, 25]]
    return data


@pytest.mark.parametrize("mode", ["union", "intersection"])
def test_shared_frame_normalizes_each_passing_ion(backend, mode):
    data = pulses()
    options = dict(backend=backend, reference_mode=mode, feature_aggregation="reference",
                   return_feature_diagnostics=True, show_progress=False, rt_seconds=data.index)
    full = find_cell_peaks(data, [760., 874.], cell_region="full", **options)
    single = find_cell_peaks(data, [874., 760.], cell_region="apex", **options)
    assert full["window_ranges"] == [(30, 32)]
    assert single["window_ranges"] == [(31, 31)]
    assert full["quantification_frames"].tolist() == [31]
    np.testing.assert_array_equal(single["peak_frames"], [31])
    np.testing.assert_array_equal(full["feature_apex_frames"], [[31, 31, 31]])
    np.testing.assert_array_equal(full["cell_df"], [[800., 80., 14.]])
    np.testing.assert_array_equal(full["cell_df"], single["cell_df"])
    np.testing.assert_array_equal(single["noise_exclusion_mask"], full["cell_mask"])
    np.testing.assert_array_equal(single["reference_peak_fwhm_s"][:, ::-1], full["reference_peak_fwhm_s"])


def test_failed_ion_does_not_choose_the_quantification_frame(backend):
    data = pulses()
    data.iloc[30:33, 1] = [10., 20., 100.]
    for mode in ("full", "half_height", "apex"):
        window = detect_cell_windows(data, [760., 874.], cell_region=mode, backend=backend,
                                     reference_min_height=[1200., 50.])
        assert window["reference_passed"].tolist() == [[False, True]]
        assert window["quantification_frames"].tolist() == [32]
        if mode != "full":
            assert window["window_ranges"] == [(32, 32)]
    window = detect_cell_windows(data, [760., 874.], cell_region="apex", backend=backend,
                                 reference_snr_threshold=200.)
    assert window["reference_passed"].tolist() == [[True, False]]
    assert window["quantification_frames"].tolist() == [30]


def test_ties_prefer_higher_snr_then_first_frame(backend):
    data = pulses()
    data.iloc[30:33] = [[0., 40., 70.], [80., 0., 14.], [0., 0., 0.]]
    windows = detect_cell_windows(data, [760., 874.], cell_region="apex", backend=backend)
    assert windows["quantification_frames"].tolist() == [31]
    data.iloc[31, 0] = 40.
    windows = detect_cell_windows(data, [760., 874.], cell_region="apex", backend=backend)
    assert windows["quantification_frames"].tolist() == [30]


@pytest.mark.parametrize("operation", ["AND", "OR"])
def test_shared_quantification_respects_logic_window(backend, operation):
    data = pulses()
    data.iloc[30:33, :2] = [[1000., 0.], [700., 60.], [0., 100.]]
    branches = {mz: detect_cell_windows(data, mz, backend=backend, cell_region="full") for mz in (760., 874.)}
    merged = combine_detections(branches, operation)
    assert merged["window_ranges"] == ([(31, 31)] if operation == "AND" else [(30, 32)])
    assert merged["quantification_frames"].tolist() == [31]


def test_shared_frame_keeps_original_scan_id_and_preview(backend):
    data = pulses()
    data.index = np.arange(len(data)) * 3 + 100
    meta = pd.DataFrame({"frame_id": data.index}, index=data.index)
    obj = CyESIData._from_aligned_frames(
        data, meta, reference_mz=[760., 874.], reference_mode="union", source_file="pulse.mzML",
        file_meta={}, dtype=np.float32, backend=backend, preview_rt=np.arange(len(data)),
        cell_region="full", feature_aggregation="reference", show_progress=False,
    )
    assert obj.obs.frame_id.tolist() == obj.obs.quantification_frame_id.tolist() == [193]
    assert obj.obs.cell_window_frames.tolist() == [3]
    np.testing.assert_array_equal(np.flatnonzero(obj.uns["eic_preview"]["confirmed_apex"]), [31])
    np.testing.assert_array_equal(obj.X, [[800., 80., 14.]])
