import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from scMM.analysis.heatmaps import expression_matrix
from scMM.analysis.prediction import predictor_matrix
from scMM.analysis.quality import cell_quality_metrics, quality_metrics
from scMM.analysis.trends import trend_data
from scMM.file.data import CyESIData
from scMM.plot.engine import PlotEngine
from scMM.webapp import _file_label_rows


def test_gui_controls_and_metrics_import_without_analysis_backends():
    code = dedent("""
        import sys
        before = set(sys.modules)
        import scMM.webapp, scMM.eic_ui, scMM.workflow_ui
        from scMM.analysis import quality_metrics
        heavy = {"scMM.file.data", "scMM.util.peak", "pyopenms", "anndata",
                 "scMM.analysis.supervised", "matplotlib", "sklearn", "umap"}
        loaded = heavy.intersection(set(sys.modules) - before)
        assert not loaded, loaded
        from scMM.plot.engine import PlotEngine
        assert "umap" not in set(sys.modules) - before
    """)
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def test_qc_reuses_raw_metrics_but_refreshes_selection(monkeypatch):
    data = CyESIData(X=sparse.csr_matrix([[2., 0.], [1., 3.]]))
    data.X = sparse.csr_matrix((2, 2))
    monkeypatch.setattr(sparse.csr_matrix, "toarray", lambda *_: pytest.fail("unexpected X read"))
    assert quality_metrics(data)["cell"]["total_intensity"].tolist() == [2., 4.]
    data.obs["cell_keep_gate"] = [0, 1]
    cell = cell_quality_metrics(data)
    assert cell["detected_features"].tolist() == [1, 2]
    assert cell["cell_active"].tolist() == [0, 1]
    assert "cell_active" not in data.obs


def test_plain_sparse_qc_uses_blocks_and_honors_partial_metadata(monkeypatch):
    values = np.tile([np.nan, -1., 0., 4.], (513, 1))
    data = AnnData(X=sparse.csr_matrix(values))
    original = sparse.csr_matrix.toarray

    def bounded(matrix, *args, **kwargs):
        assert matrix.shape[0] < len(values)
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(sparse.csr_matrix, "toarray", bounded)
    result = cell_quality_metrics(data)
    np.testing.assert_array_equal(result["total_intensity"], np.nansum(values, axis=1))
    np.testing.assert_array_equal(result["detected_features"], np.count_nonzero(values > 0, axis=1))
    data.obs["raw_total_intensity"] = 20.
    assert cell_quality_metrics(data)["total_intensity"].eq(20.).all()
    processed = CyESIData(X=data.X.copy())
    np.testing.assert_array_equal(processed.obs["raw_total_intensity"], np.nansum(values, axis=1))
    processed.obs["detected_features"] = 0
    processed.ensure_cell_quality_metrics(overwrite=True)
    assert processed.obs["detected_features"].eq(1).all()


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_masked_feature_slices_preserve_order(storage, tmp_path, monkeypatch):
    values = np.arange(20, dtype=np.float32).reshape(4, 5)
    data = CyESIData(X=storage(values))
    data.obs["time"] = np.arange(4)
    data.obs["cell_keep_a"] = [0, 1, 0, 1]
    data.var["feature_keep_b"] = [0, 1, 0, 0, 1]
    engine = PlotEngine(data, tmp_path, copy=False)
    if sparse.issparse(data.X):
        original = storage.toarray

        def bounded(matrix, *args, **kwargs):
            assert matrix.shape == (2, 2)
            return original(matrix, *args, **kwargs)

        monkeypatch.setattr(storage, "toarray", bounded)
    expected = values[np.ix_([1, 3], [1, 4])]
    np.testing.assert_array_equal(engine._get_X(), expected)
    features = data.var_names[[4, 1]]
    np.testing.assert_array_equal(expression_matrix(data, features)[0], expected[:, ::-1])
    np.testing.assert_array_equal(trend_data(data, "time", features)[1], expected[:, ::-1])
    np.testing.assert_array_equal(predictor_matrix(data, data.cell_keep_mask(), [4, 1]), expected[:, ::-1])


def test_file_labels_preserve_order_and_mixed_groups():
    obs = pd.DataFrame({"source_file": ["b", "a", "b", "a"], "group": [1, 2, 3, None]})
    rows = _file_label_rows(obs, ["a", "b", "c"], "group")
    assert [row["source_file"] for row in rows] == ["a", "b", "c"]
    assert [row["label"] for row in rows] == ["2.0", "", ""]
