from multiprocessing import active_children
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scMM.file.file_workers import FileWorkers
from scMM.util.peak import denoise_cell_features, quantify_cell_features
from scMM.workflows import ProcessingConfig


@pytest.mark.parametrize("fail", [False, True])
def test_numeric_worker_handoff_and_cleanup(tmp_path, fail):
    files = [tmp_path / f"{i}.raw" for i in range(2)]
    pool = FileWorkers(ProcessingConfig(files, "out.h5ad", [200.]), tmp_path)
    owner = SimpleNamespace(records={}, calibrations={})
    data = pd.DataFrame(np.zeros((35, 4), dtype=np.float32), columns=[200., 201., 202., 203.])
    data.iloc[7] = [50., 3., 0., 0.]
    data.iloc[21] = [40., 7., 0., np.nan]
    detection = dict(cell_mask=np.isin(data.index, [7, 21]), window_ranges=[(7, 7), (21, 21)],
                     reference_noise_floor=1.)
    params = dict(feature_snr=0., baseline_window=5, noise_window=7, feature_block_size=2)
    item = tmp_path / "trace.npy"
    np.save(item, data.to_numpy())
    jobs = {p: (item, data.index, data.columns, detection, [0], params, .5) for p in files}
    if fail:
        item.unlink()
    try:
        pool.resize(2)
        pool._start(pool.standby, 2, numeric_only=True)
        if fail:
            with pytest.raises(RuntimeError, match="trace.npy"):
                pool.execute("_denoise_file", jobs, 2, lambda *_: None, owner)
        else:
            results = pool.execute("_denoise_file", jobs, 2, lambda *_: None, owner)
            assert [p for p, _ in results] == files
            peaks = denoise_cell_features(data, detection, reference_indices=[0], show_progress=False,
                                          baseline_window=5, noise_window=7, feature_block_size=2)
            ref = quantify_cell_features(data, detection, peaks, 0., .5)
            for _, result in results:
                assert "reference_noise_floor" not in result
                pd.testing.assert_frame_equal(result["cell_df"], ref["cell_df"], check_exact=True)
                for key in ("feature_snr", "eic_valid", "kept_columns", "zero_fraction"):
                    np.testing.assert_array_equal(result[key], ref[key], strict=True)
        assert len(pool.retiring) == 2 and not pool.standby
        assert all(channel.closed for channel, _ in pool.retiring)
    finally:
        pool.close(abort=fail)
    assert not [p for p in active_children() if p.name in {"scmeta-file", "scmeta-quant"}]
    if not fail:
        item.unlink()


def test_low_memory_skips_extra_workers(monkeypatch, tmp_path):
    import psutil

    files = [tmp_path / f"{i}.raw" for i in range(2)]
    pool = FileWorkers(ProcessingConfig(files, "out.h5ad", [200.]), tmp_path)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=1024))
    monkeypatch.setattr(pool, "_start", lambda *a, **k: pytest.fail("unexpected worker group"))
    pool.prepare_quantification(2, files)
    assert not pool.standby


def test_pipeline_resumes_early_jobs_once_in_input_order(tmp_path):
    files = [tmp_path / f"{i}.raw" for i in range(5)]
    pool = FileWorkers(ProcessingConfig(files, "out.h5ad", [200.]), tmp_path)
    owner = SimpleNamespace(records={}, calibrations={})
    params = dict(feature_snr=0., baseline_window=5, noise_window=7, feature_block_size=1)
    detection = dict(cell_mask=np.arange(13) == 6, window_ranges=[(6, 6)], reference_noise_floor=1.)
    jobs = {}
    for i, path in enumerate(files):
        x = np.zeros((13, 1), dtype=np.float32)
        x[6] = 50 + i
        item = path.with_suffix(".npy")
        np.save(item, x)
        jobs[path] = (item, pd.RangeIndex(13), np.array([200.]), detection, [0], params, .9)
    try:
        pool._start(pool.standby, 2, numeric_only=True)
        for path in (files[3], files[1]):
            pool.start_quantification(path, jobs[path])
            jobs[path] = None  # Resubmitting these would fail.
        results = pool.execute("_denoise_file", jobs, 2, lambda *_: None, owner)
        assert [p for p, _ in results] == files
        assert [r["cell_df"].iloc[0, 0] for _, r in results] == [50, 51, 52, 53, 54]
        assert not pool.started
    finally:
        pool.close(abort=True)
    assert not [p for p in active_children() if p.name == "scmeta-quant"]
