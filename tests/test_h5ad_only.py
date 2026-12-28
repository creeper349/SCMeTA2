import numpy as np
import pytest

from scMM.cli import build_parser
from scMM.file.data import CyESIData
from scMM.workflows import ProcessingConfig, run_processing


@pytest.mark.parametrize("legacy", [{}, {"create_qc": True}])
def test_processing_writes_only_h5ad(tmp_path, monkeypatch, legacy):
    source = tmp_path / "source.mzML"
    source.touch()
    data = CyESIData(X=np.ones((2, 2)))
    monkeypatch.setattr(CyESIData, "load_from_file", lambda *args, **kwargs: data)
    config = ProcessingConfig(str(source), tmp_path / "result.h5ad", [200.], **legacy)
    _, output, qc = run_processing(config)
    assert qc is None and output.is_file()
    assert set(tmp_path.iterdir()) == {source, output}


def test_cli_exposes_no_pdf_command():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["qc", "source.h5ad", "report.pdf"])
    assert exc.value.code == 2
