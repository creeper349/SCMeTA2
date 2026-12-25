import numpy as np
import pandas as pd
import pytest

from scMM.file.data import CyESIData
from scMM.processing_graph import workflow_template
from scMM.util import _denoise_fast as fast, peak
from scMM.workflows import ProcessingConfig, run_processing
from test_file_workers import inputs
from test_lockmass_eic import OPTIONS
from test_native_denoise import example


@pytest.mark.parametrize("route", ["single", "files", "inline", "separate"])
def test_python_backend_skips_native_denoising(tmp_path, monkeypatch, route):
    def reject(*args, **kwargs):
        pytest.fail("The Python backend entered native denoising")

    monkeypatch.setattr(fast, "prepare", reject)
    options = inputs(tmp_path)
    paths = options["input_path"]
    if route in {"single", "files"}:
        settings = dict(OPTIONS, backend="python", lockmass=options["lockmass"])
        if route == "single":
            data = CyESIData.load_from_file(paths[0], **settings)
        else:
            data = CyESIData.load_from_directory(paths, **settings)
    else:
        graph = workflow_template("cells")
        for node in graph["nodes"]:
            if node["kind"] == "denoise":
                node["parameters"]["denoise_execution"] = route
        config = ProcessingConfig(**options, backend="python", output_path=tmp_path / "result.h5ad")
        data, *_ = run_processing(config, workflow=graph)
    assert data.n_obs == (1 if route == "single" else len(paths))


@pytest.mark.skipif(not fast.status()["available"], reason="requires the Windows denoising DLL")
def test_native_backend_overrides_environment_for_reference_and_features(monkeypatch):
    data, _ = example(8)
    data.columns = np.arange(100., 108.)
    data.iloc[:, 0] = 0.
    data.iloc[40:42, 0] = 20.
    monkeypatch.setenv("SCMM_V12", "0")
    monkeypatch.setenv("SCMETA_DENOISE", "off")
    assert not fast.status()["enabled"]
    expected = peak.find_cell_peaks(data, 100., backend="python", show_progress=False)
    fast.status(reset=True)
    result = peak.find_cell_peaks(data, 100., backend="native", show_progress=False)
    status = fast.status(backend="native")
    assert status["enabled"] and status["native_blocks"] == 2
    pd.testing.assert_frame_equal(result["cell_df"], expected["cell_df"], check_exact=True)
    for key in ("reference_peak_snr", "feature_snr"):
        np.testing.assert_array_equal(result[key], expected[key], strict=True)
