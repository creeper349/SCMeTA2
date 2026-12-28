from copy import deepcopy

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM.processing_graph import workflow_template
from scMM.trial_compare import independent_inputs
from scMM.trial_validation import _validate, validation_graph
from test_lockmass_eic import acquisition


def test_validate_one_source_per_file_without_changing_training_graph(tmp_path):
    a, b = [str(tmp_path / name) for name in ("a.mzML", "b.mzML")]
    graph = workflow_template("cells")
    graph["nodes"][0]["parameters"]["files"] = [a]
    method, remapped = validation_graph(graph, [a])
    assert remapped == ["frames"]
    assert method["nodes"][0]["parameters"]["files"] is None
    assert graph["nodes"][0]["parameters"]["files"] == [a]
    other = deepcopy(graph["nodes"][0])
    other["id"] = "additional"
    graph["nodes"].append(other)
    graph["connections"][0]["source"] = "additional"
    assert set(validation_graph(graph, [a])[1]) == {"frames", "additional"}
    other["parameters"]["files"] = [b]
    with pytest.raises(ValueError):
        validation_graph(graph, [a, b])
    with pytest.raises(ValueError):
        independent_inputs([str(tmp_path / "subdir" / ".." / "a.mzML")], [a])


def test_validate_skips_opposite_polarity(monkeypatch, tmp_path):
    files = [str(tmp_path / name) for name in ("plus.mzML", "minus.mzML")]
    acquisition_rows = [dict(file=f, polarity=pol) for f, pol in zip(files, "+-")]
    monkeypatch.setattr("scMM.trial_validation.read_acquisition_settings", lambda _: {"files": acquisition_rows})
    monkeypatch.setattr("scMM.trial_validation.validate", lambda a, b, paths, *args: (pd.DataFrame({"file": paths}), []))
    detail, skipped = _validate({}, {}, files, [{"polarity": "+"}], 10., {}, 3, None)
    assert detail.file.tolist() == files[:1]
    assert len(skipped) == 1 and "minus.mzML" in skipped[0]


def test_independent_validation_ui_runs_once_with_unseen_mzml(tmp_path):
    training = str(tmp_path / "training.mzML")
    test = str(tmp_path / "independent.mzML")
    acquisition(training, drift=0)
    acquisition(test, drift=0, extra=True)
    app = AppTest.from_string(
        """
import streamlit
from scMM.webapp import _state, _terminal
from scMM.i18n import localize
from scMM.trial_ui import Draft
from scMM.trial_validation import validation_panel
from scMM.processing_graph import workflow_template

st = localize(streamlit)
_state(st)
draft = st.session_state.setdefault("example", Draft())
draft.choices = st.session_state.files
graph = workflow_template("cells")
graph["parameters"] = dict(reference_mz=[200.], mz_min=198., mz_max=212., resolution=35000.,
                           cell_threshold=3., ms_peak_snr_threshold=0., prominence_ratio=.01,
                           baseline_window=9, noise_window=11, feature_snr=3., reference_snr_threshold=3.)
graph["nodes"][0]["parameters"]["files"] = draft.choices[:1]
draft.current = dict(graph=graph, paths=tuple(draft.choices[:1]), assets={})
draft.ions = [{"role": "cell", "mz": 210., "name": "positive", "polarity": "+"},
              {"role": "background", "mz": 205., "name": "negative", "polarity": "+"}]
draft.ppm = st.session_state.get("ppm",10.)
validation_panel(st, draft, graph, _terminal(st), "check")
""",
        default_timeout=45,
    )
    app.session_state.files = [training, test]
    app.run()
    assert not app.exception
    assert app.multiselect(key="check_files").options == [test]
    assert app.multiselect(key="check_files").value == []
    assert "validation" not in app.session_state.example
    app.text_area(key="check_paths").set_value(str(tmp_path)).run()
    assert app.multiselect(key="check_files").value == [test]
    app.button(key="check_run").click().run()
    assert not app.exception and not app.error, [item.value for item in app.error]
    saved, (detail, skipped) = app.session_state.example.validation
    assert not skipped
    assert saved["paths"] == [test] and detail.file.tolist() == [test]
    assert detail.cells.iloc[0] == 1 and detail.ctrl_fdp.iloc[0] == .5
    assert app.metric[0].value == "50.00%"
    assert app.session_state.example.current["graph"]["nodes"][0]["parameters"]["files"] == [training]
    assert not list(tmp_path.glob("*.h5ad"))
    app.session_state.ppm = 8.
    app.run()
    assert not app.exception and len(app.metric) == 0
