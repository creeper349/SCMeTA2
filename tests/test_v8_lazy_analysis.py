"""Guard against eager imports and engine creation during UI-only actions."""
from pathlib import Path
import subprocess
import sys
import textwrap


def test_analysis_exports_and_pca_do_not_require_umap(tmp_path):
    # A fresh interpreter avoids dependencies imported by unrelated tests.
    script = """
        import sys
        import scMM.analysis as analysis

        assert set(analysis.__all__) <= set(dir(analysis))
        assert all("scMM.analysis." + name not in sys.modules
                   for name in ("raw_preview", "quality", "supervised"))
        raw = analysis.raw_preview
        from scMM.analysis import spectrum_preview
        assert spectrum_preview is raw.spectrum_preview
        assert "scMM.analysis.quality" not in sys.modules
        assert "scMM.analysis.supervised" not in sys.modules

        import numpy as np
        from anndata import AnnData
        from scMM.plot.engine import PlotEngine
        cells = AnnData(np.random.default_rng(1).normal(size=(12, 5)))
        engine = PlotEngine(cells, sys.argv[1], copy=False)
        scores = engine.pca(n_components=2)
        np.testing.assert_array_equal(scores, cells.obsm["X_pca"])
        assert "umap" not in sys.modules
        assert "scMM.analysis.supervised" not in sys.modules
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(script), str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[1], check=True, timeout=90)


def test_cluster_diagnostics_wait_for_click(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from scMM import webapp

    calls = []
    real_engine = webapp._engine

    def observe(data):
        calls.append(data)
        return real_engine(data)

    monkeypatch.setattr(webapp, "_engine", observe)
    script = """
        import streamlit as st
        import numpy as np
        from scMM.clustering_ui import render_cluster_evaluation
        from scMM.file.data import CyESIData
        from scMM.webapp import _state
        _state(st)
        if st.session_state.data is None:
            data = CyESIData(X=np.random.default_rng(1).normal(size=(12, 5)))
            data.obs["label"] = ["group_a"] * 6 + ["group_b"] * 6
            st.session_state.data = data
        render_cluster_evaluation(st, st.session_state.data, {})
    """
    app = AppTest.from_string(textwrap.dedent(script), default_timeout=40).run()
    assert not app.exception and not calls
    app.radio(key="cluster_qc_mode").set_value("参数比较与建议").run()
    assert not app.exception and not calls
    app.radio(key="cluster_qc_mode").set_value("当前聚类诊断").run()
    assert not app.exception and not calls
    next(b for b in app.button if b.label == "评估聚类").click().run()
    assert not app.exception and not app.error
    assert len(calls) == 1 and calls[0] is app.session_state.data
    assert app.session_state.cluster_evaluation is not None
    app.run()
    assert not app.exception and len(calls) == 1
