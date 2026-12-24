"""Per-cell QC, filter changes and the preprocessing page."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from streamlit.testing.v1 import AppTest

from scMM.analysis.quality import cell_quality_metrics, quality_metrics


def test_stored_qc_needs_no_matrix_and_tracks_filter_changes():
    class Stored:
        obs = pd.DataFrame({"raw_total_intensity": [5.0, 7.0], "detected_features": [3, 4]})
        keep = np.array([True, False])

        @property
        def X(self):
            raise AssertionError("Stored QC metrics must not read the active layer")

        def ensure_cell_quality_metrics(self):
            raise AssertionError("The raw metrics already exist")

        def cell_keep_mask(self):
            return self.keep

    data = Stored()
    first = cell_quality_metrics(data)
    assert first.total_intensity.tolist() == [5.0, 7.0]
    assert first.cell_active.tolist() == [1, 0]
    data.keep[:] = [False, True]
    assert cell_quality_metrics(data).cell_active.tolist() == [0, 1]
    assert first.cell_active.tolist() == [1, 0]
    assert "cell_active" not in data.obs


def test_missing_metrics_keep_original_dtypes_and_file_statistics():
    x = np.array([[2., np.nan], [0., 8.], [2., 3.]], dtype=np.float32)
    obs = pd.DataFrame({"source_file": ["a", "b", "a"]}, index=["c", "a", "b"])
    data = SimpleNamespace(X=csr_matrix(x), obs=obs)
    expected = obs.copy()
    expected["total_intensity"] = np.nansum(x, axis=1)
    expected["detected_features"] = np.count_nonzero(x > 0, axis=1)
    metrics = quality_metrics(data)
    pd.testing.assert_frame_equal(metrics["cell"], expected, check_exact=True)
    pd.testing.assert_frame_equal(
        metrics["file"],
        expected.groupby("source_file", observed=True)[["total_intensity", "detected_features"]]
        .agg(["count", "mean", "median", "std", "min", "max"]),
        check_exact=True,
    )
    obs["raw_total_intensity"] = [9., 10., 11.]
    assert cell_quality_metrics(data).total_intensity.tolist() == [9., 10., 11.]


def test_detection_save_updates_rest_of_page_and_preserves_qc_controls():
    app = AppTest.from_string("""
import streamlit as st
import numpy as np
from scMM.file.data import CyESIData
from scMM.webapp import _state, page_preprocess
_state(st)
if st.session_state.data is None:
    st.session_state.data = CyESIData(X=np.array([[1., 2.], [0., 3.], [0., 5.]]))
page_preprocess()
""", default_timeout=40).run()
    assert not app.exception
    app.number_input(key="qc_bins").set_value(31).run()
    next(w for w in app.number_input if w.label == "最低检出率").set_value(.5).run()
    assert "feature_keep_detection_rate" not in app.session_state.data.var
    next(b for b in app.button if b.label == "计算检出率并写入特征标签").click().run()
    assert not app.exception and not app.error
    assert app.session_state.data.feature_keep_mask().tolist() == [False, True]
    assert app.selectbox(key="restore_feature_filter").value == "feature_keep_detection_rate"
    assert app.number_input(key="qc_bins").value == 31
    app.button(key="qc_histogram_export_open").click().run()
    assert not app.exception
    assert app.button(key="qc_histogram_preview")
