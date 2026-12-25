import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def test_worker_startup_and_qc_imports_are_independent():
    # Windows workers start with a fresh interpreter, unlike the pytest process.
    code = dedent("""
        import sys
        before = set(sys.modules)
        import scMM.analysis
        import scMM.file.file_workers
        import scMM.file.graph_job
        import scMM.processing_graph
        from scMM.workflows import ProcessingConfig, load_metadata_csv

        config = ProcessingConfig(["input.raw"], "out.h5ad", [200.0])
        assert load_metadata_csv(config.metadata_path) is None
        heavy = {
            "anndata", "matplotlib", "numpy", "pandas", "pyopenms", "scipy", "sklearn",
            "scMM.file.data", "scMM.util.peak", "scMM.util.annotation",
            "scMM.analysis.raw_preview", "scMM.analysis.quality", "scMM.analysis.supervised",
        }
        loaded = heavy.intersection(set(sys.modules) - before)
        assert not loaded, loaded

        import scMM.file.quantification
        assert not {"pyopenms", "clr", "pythonnet", "anndata", "scMM.file.data"}.intersection(sys.modules)

        import scMM.file.graph_processing
        assert not {"anndata", "scMM.file.data", "scMM.analysis.supervised"}.intersection(sys.modules)

        from scMM.analysis import render_quality_report
        assert callable(render_quality_report)
        assert "scMM.analysis.supervised" not in sys.modules
        assert "scMM.analysis.raw_preview" not in sys.modules
    """)
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def test_public_imports_remain_callable():
    from scMM.util.normalize import normalize as implementation
    from scMM.util import normalize, timer, SDFMzSearcher
    from scMM.analysis import SupervisedAnalyzer, spectrum_preview
    from scMM.analysis.supervised import SupervisedAnalyzer as analyzer
    from scMM.analysis.raw_preview import spectrum_preview as preview

    assert normalize is implementation
    assert normalize([[1, 3]]).tolist() == [[0.25, 0.75]]
    assert callable(timer) and callable(SDFMzSearcher)
    assert SupervisedAnalyzer is analyzer
    assert spectrum_preview is preview
