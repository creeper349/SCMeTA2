import numpy as np
import pytest

from scMM.cli import build_parser
from scMM.file import compute, data, mass_axis
from scMM.workflows import ProcessingConfig, run_processing
from test_lockmass_eic import OPTIONS, acquisition


@pytest.fixture
def thread_calls(monkeypatch):
    monkeypatch.setattr(compute, "_cores", lambda: 8)
    monkeypatch.setattr(compute, "worker_count", lambda _: 16)
    monkeypatch.setattr(compute, "available_bytes", lambda: 8 << 30)
    observed = {}

    def record(module, name, step, key="parallel_workers"):
        real = getattr(module, name)

        def capture(*args, **kwargs):
            observed[step] = kwargs[key]
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, capture)

    record(data, "sum_spec", "spectrum")
    record(data, "filter_spectrum", "candidates", "stat_workers")
    record(mass_axis, "filter_spectrum", "candidates", "stat_workers")
    record(data, "align_frame", "eic")
    record(data, "find_cell_peaks", "denoise")
    return observed


@pytest.mark.parametrize("strategy", ["single", "shared", "independent"])
def test_legacy_loaders_use_automatic_or_individually_disabled_threads(tmp_path, strategy, thread_calls):
    path = tmp_path / "source.mzML"
    acquisition(path, drift=0, extra=True)

    def load(**settings):
        opts = dict(OPTIONS, feature_block_size=64, **settings)
        if strategy == "single":
            return data.CyESIData.load_from_file(path, **opts)
        return data.CyESIData.load_from_directory([path], feature_strategy=strategy, **opts)

    serial = load(parallel_workers=1)
    assert thread_calls == dict.fromkeys(data.THREAD_STEPS, 1)
    auto = load()
    assert thread_calls == dict(spectrum=8, candidates=6, eic=8, denoise=8)
    np.testing.assert_array_equal(auto.X, serial.X, strict=True)
    np.testing.assert_array_equal(auto.layers["feature_snr"], serial.layers["feature_snr"], strict=True)
    for step in data.THREAD_STEPS:
        mixed = load(parallel_workers=2, serial_steps=(step,))
        assert thread_calls == {key: 1 if key == step else 2 for key in data.THREAD_STEPS}
        np.testing.assert_array_equal(mixed.X, serial.X, strict=True)
        np.testing.assert_array_equal(mixed.layers["feature_snr"], serial.layers["feature_snr"], strict=True)


def test_legacy_uploaded_spectrum_obeys_step_selection(tmp_path, thread_calls):
    path = tmp_path / "source.mzML"
    acquisition(path, drift=0)
    direct = data.CyESIData.load_from_file(path, **OPTIONS)
    spectrum = direct.uns["summed_spectra"][path.name]
    thread_calls.clear()
    config = ProcessingConfig(str(path), str(tmp_path / "example.h5ad"), [200.], mz_min=198., mz_max=212.,
                              create_qc=False, ms_peak_snr_threshold=0., feature_snr=0., cell_threshold=3.,
                              baseline_window=9, noise_window=11, feature_block_size=256,
                              mass_axis=(spectrum["mz"], spectrum["intensity"]), serial_steps=("candidates",))
    result, *_ = run_processing(config)
    blocks = (len(spectrum["candidate_mz"]) + 255) // 256
    assert thread_calls == dict(candidates=1, eic=8, denoise=min(8, blocks))
    np.testing.assert_array_equal(result.X, direct.X, strict=True)


def test_cli_thread_controls(monkeypatch, tmp_path):
    args = build_parser().parse_args(["process", "input.mzML", str(tmp_path / "output.h5ad"),
                                      "--reference-mz", "200", "--threads", "4", "--serial-steps", "eic", "denoise"])
    observed = {}

    def load(path, **kwargs):
        observed.update(kwargs)
        return data.CyESIData(X=np.ones((1, 1)))

    monkeypatch.setattr(data.CyESIData, "load_from_file", load)
    assert args.func(args) == 0
    assert observed["parallel_workers"] == 4 and observed["serial_steps"] == ["eic", "denoise"]
    assert data._step_workers(0, ()) == dict.fromkeys(data.THREAD_STEPS, data.worker_count(0))
    with pytest.raises(ValueError, match="Unknown serial steps"):
        data._step_workers(None, ("wrong",))
