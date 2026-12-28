import numpy as np
import pandas as pd
import pytest

from scMM.file._acceleration import native_kernels
from scMM.util.peak import _pulse_windows, detect_cell_windows, denoise_cell_features


@pytest.fixture(params=["python", "native"])
def backend(request):
    if request.param == "native":
        try:
            native_kernels("native")
        except RuntimeError as error:
            pytest.skip(str(error))
    return request.param


@pytest.mark.parametrize("values, apices, ranges", [
    ([], [], []),
    ([0, 0], [], []),
    ([8], [0], [(0, 0)]),
    ([9, 8, 7, 0, 7, 8, 9], [0, 6], [(0, 2), (4, 6)]),
    ([20, 20, 10, 10, 18, 18], [0, 4], [(0, 2), (3, 5)]),
    ([7, 11, 12, 12, 12, 9], [2], [(0, 5)]),
    ([15, 8, 8, 8, 16, 0, 10, 6, 9], [0, 4, 6, 8], [(0, 2), (3, 4), (6, 7), (8, 8)]),
    ([39328, 10206600, 45359, 4280292, 27215, 295795], [1, 3, 5], [(0, 2), (3, 4), (5, 5)]),
])
def test_valleys_partition_every_selected_frame_once(backend, values, apices, ranges):
    trace = np.asarray(values, dtype=float)
    labels, peaks, windows = _pulse_windows(trace, trace > 5, backend)
    assert windows == ranges
    np.testing.assert_array_equal(peaks, apices)
    np.testing.assert_array_equal(labels > 0, trace > 5)
    for i, (start, end) in enumerate(ranges, 1):
        np.testing.assert_array_equal(labels[start:end + 1], i)


@pytest.mark.parametrize("valley", [10, 60])
def test_valley_only_shared_for_width_interpolation(backend, valley):
    data = pd.DataFrame(0., index=range(65), columns=[760., 848.])
    data.iloc[30:33] = [[100, 8], [valley, 99], [80, 15]]
    detected = detect_cell_windows(data, [760.], backend=backend, rt_seconds=np.arange(len(data)),
                                   reference_min_height=90)
    assert detected["window_ranges"] == [(30, 30 if valley == 10 else 31), (32, 32)]
    np.testing.assert_array_equal(detected["reference_confirmed_before_height"], [True, True])
    np.testing.assert_array_equal(detected["reference_confirmed"], [True, False])
    widths = detected["reference_peak_fwhm_s"][:, 0]
    if valley == 10:
        np.testing.assert_allclose(widths, [.5 + 50/90, 40/70 + .5])
    else:
        assert np.isnan(widths).all()
    result = denoise_cell_features(data, detected, backend=backend, show_progress=False)
    np.testing.assert_array_equal(result["intensity"], [[100, 8 if valley == 10 else 99], [80, 15]])


@pytest.mark.parametrize("mode", ["union", "intersection"])
def test_multi_reference_ratio_still_controls_frame_eligibility(backend, mode):
    data = pd.DataFrame(0., index=range(65), columns=[760., 874.])
    data.iloc[30:34] = [[100, 90], [10, 20], [80, 70], [20, 0]]
    detected = detect_cell_windows(data, data.columns, backend=backend, reference_mode=mode)
    assert detected["window_ranges"] == [(30, 30), (32, 32)]
    full = detect_cell_windows(data, data.columns, backend=backend, reference_mode=mode, trim_half_height=False)
    assert full["window_ranges"] == [(30, 31), (32, 33 if mode == "union" else 32)]
    np.testing.assert_array_equal(detected["reference_confirmed"], [True, True])


def test_trim_keeps_the_three_real_apices_and_preserves_reference_qc(backend):
    data = pd.DataFrame(0., index=range(65), columns=[760.5851, 848.77])
    data.iloc[30:36, 0] = [39328, 10206600, 45359, 4280292, 27215, 295795]
    data.iloc[30:36, 1] = [90, 8, 99, 15, 90, 18]
    opts = dict(backend=backend, rt_seconds=np.arange(len(data)) * .075)
    full = detect_cell_windows(data, 760.5851, trim_half_height=False, **opts)
    core = detect_cell_windows(data, 760.5851, **opts)
    assert full["window_ranges"] == [(30, 32), (33, 34), (35, 35)]
    assert core["window_ranges"] == [(31, 31), (33, 33), (35, 35)]
    np.testing.assert_array_equal(core["labeled_mask"][30:36], [0, 1, 0, 2, 0, 3])
    np.testing.assert_array_equal(core["noise_exclusion_mask"], full["cell_mask"])
    np.testing.assert_array_equal(np.flatnonzero(core["cell_mask"]), core["peak_frames"])
    for key in ("reference_peak_fwhm_s", "reference_peak_snr", "reference_confirmed"):
        np.testing.assert_array_equal(core[key], full[key])
    out = denoise_cell_features(data, core, backend=backend, show_progress=False)
    np.testing.assert_array_equal(out["intensity"][:, 1], [8, 15, 18])


def test_trim_is_inclusive_and_uses_net_height(backend):
    data = pd.DataFrame(10., index=range(65), columns=[760.])
    data.iloc[30:36, 0] = [29, 30, 50, 50, 30, 29]
    core = detect_cell_windows(data, 760., cell_signal_threshold=2, backend=backend)
    assert core["window_ranges"] == [(31, 34)]
    assert core["peak_frames"].tolist() == [32]


def test_half_height_window_is_contiguous_when_net_and_ratio_apices_differ(backend):
    data = pd.DataFrame(0., index=range(65), columns=[760.])
    data.iloc[30:35, 0] = [20, 7, 24, 21, 14]

    def baseline(signal, **kwargs):
        b = np.zeros_like(signal)
        b[30:35, 0] = [2, .5, 1.5, 1, .5]
        return b

    core = detect_cell_windows(data, 760., baseline_filter=baseline, backend=backend)
    assert core["window_ranges"] == [(32, 34)]
    assert core["peak_frames"].tolist() == [32]


def test_native_boundary_dispatch_and_random_parity(monkeypatch):
    try:
        kernels = native_kernels("native")
    except RuntimeError as error:
        pytest.skip(str(error))
    original = kernels.pulse_boundaries
    calls = []

    def spy(score, left, right):
        calls.append(len(left))
        return original(score, left, right)

    monkeypatch.setattr(kernels, "pulse_boundaries", spy)
    trace = np.random.default_rng(42).integers(0, 8, size=12000).astype(np.float32)
    expected = _pulse_windows(trace, trace > 1, "python")
    actual = _pulse_windows(trace, trace > 1, "native")
    assert len(calls) == 1 and calls[0] > 100
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
