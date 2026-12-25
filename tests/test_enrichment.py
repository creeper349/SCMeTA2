import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from streamlit.testing.v1 import AppTest

from scMM.analysis.enrichment import (
    analyze, annotation_records, contrast_scope, differential_input, map_candidates, member_details, multigroup_input,
)
from scMM.analysis.metabolite_ontology import load_ontology
from scMM.file.data import CyESIData


LION = Path(__file__).resolve().parents[1] / "lib" / "LION.obo"


def sample_data():
    names = ["PC 34:1/PE 34:1", "PC 32:0", "PC 36:1", "PC 38:4", "PC 40:10",
             "PE 38:4", "PE 36:2", "PE 32:0", "PE 36:1", "PE 36:3", "FA 16:0", "FA 18:0", "FA 18:1", "FA 20:4"]
    x = np.random.default_rng(42).uniform(1, 2, (40, len(names)))
    x[:20, :5] *= 6
    x[20:, 5:10] *= 6
    return CyESIData(X=x, obs=pd.DataFrame({"group": ["A"]*20 + ["B"]*20}, index=[str(i) for i in range(40)]),
                     var=pd.DataFrame({"mz": np.arange(100, 114.), "annotation": names},
                                      index=[f"f{i}" for i in range(len(names))]))


def test_chain_slashes_empty_annotations_and_obs():
    data = sample_data()
    data.var.iloc[:4, 1] = ["PC 16:0/18:1/PE 34:1", "unknown", "nan", "未注释"]
    data.var["annotation_isotope"] = (data.var_names == "f4").astype(int)
    data.set_feature_filter("exclude", data.var_names != "f5")
    records = annotation_records(data)
    assert records.name.tolist()[:2] == ["PC 16:0/18:1", "PE 34:1"]
    assert not set("f1 f2 f3 f4 f5".split()).intersection(records.feature_id)
    data.obs["id"] = ["f6", "f7", "f4", "missing"]*10
    data.obs["label"] = ["A", "B", "C", "D"]*10
    records = annotation_records(data, source="obs", feature_key="id", name_key="label")
    assert records.name.tolist() == ["A", "B"]
    assert records.feature_id.tolist() == ["f6", "f7"]
    old = contrast_scope(data, "group")
    data.obs.loc["0", "group"] = "B"
    assert old != contrast_scope(data, "group")


def test_collapsed_candidates_and_edits():
    data = sample_data()
    members = [dict(name="PC 16:0/18:1", database_id="X"), dict(name="PC 18:1/16:0", database_id="Y")]
    table = pd.DataFrame(dict(feature_id=["f1", "f2", "f3"], name=["PC 34:1", "edited", "ignored"],
                              match_level="MS1", is_isotope=False, accepted=[True, True, False],
                              candidate_metrics=json.dumps(members), report_level=["species", "manual", "unchanged"],
                              isomer_count=[2, 1, 1], database_id="X"))
    data.uns["annotation"] = {"table": table}
    records = annotation_records(data, source="table")
    assert records.database_id.tolist() == ["X", "Y", ""]
    assert records.name.iloc[-1] == "edited"
    report = annotation_records(data, source="table", expand=False)
    assert report.name.tolist() == ["PC 34:1", "edited"]
    assert report.database_id.eq("").all()


def test_rank_statistic_directions():
    raw = pd.DataFrame(dict(feature_id=list("abc"), n_a=4, n_b=5, statistic=[20, 0, np.nan],
                            mean_a=[4, 2, 1], mean_b=[2, 4, 1], log2_fold_change=[1., -1., 0.],
                            p_value=[.001, .01, np.nan], fdr=[.002, .02, np.nan]))
    assert differential_input(raw, rank="statistic").rank_score.tolist() == [1, -1]
    assert differential_input(raw, test="welch", rank="statistic").rank_score.tolist() == [20, 0]
    assert differential_input(raw).rank_score.tolist() == [3, -2]


@pytest.mark.parametrize("test,reference", [("ANOVA", stats.f_oneway), ("Kruskal-Wallis", stats.kruskal)])
def test_multigroup_uses_only_selected_active_cells_and_features(test, reference):
    from scipy.sparse import csr_matrix

    data = sample_data()
    data.obs["dose"] = np.repeat([0, 1, 2, 3], 10)
    data.set_cell_filter("gate", np.arange(40) != 0)
    data.set_feature_filter("gate", data.var_names != "f12")
    data.X[30:] = 1e5
    data.X[10:18, 1] = 0.
    data.X[2, 2] = np.nan
    data.X[:, 3] = 5.
    expected = []
    for j in [0, 2, *range(4, 12), 13]:
        values = data.X[:, j]
        expected.append(reference(values[1:10], values[10:20], values[20:30], nan_policy="omit"))
    data.X = csr_matrix(data.X)
    args = (data, "dose", ["0", "1", "2"])
    result = multigroup_input(*args, test=test, include_zeros=False)
    assert set(result.index) == set(data.var_names) - {"f1", "f12"}
    assert not {"direction", "log2_fold_change"}.intersection(result)
    assert result.loc["f3", "statistic"] == 0 and result.loc["f3", "p_value"] == 1
    np.testing.assert_allclose(result.drop("f3")[["statistic", "p_value"]], expected)
    np.testing.assert_allclose(result.fdr, stats.false_discovery_control(result.p_value))
    np.testing.assert_allclose(result.rank_score, result.statistic)
    assert result.foreground.equals(result.fdr <= .05)
    with_zeros = multigroup_input(*args, test=test, rank="neg_log_p", cutoff=.1, metric="p_value")
    assert "f1" in with_zeros.index
    assert with_zeros.foreground.equals(with_zeros.p_value <= .1)
    np.testing.assert_allclose(with_zeros.rank_score, -np.log10(with_zeros.p_value))
    reversed_groups = multigroup_input(data, "dose", ["2", "0", "1"], test=test, include_zeros=False)
    pd.testing.assert_frame_equal(result, reversed_groups)


def test_sdf_identifiers_reach_enrichment(tmp_path):
    from scMM.analysis.annotation import ADDUCTS, accept_annotations, annotate_features, load_annotation_database

    sample = tmp_path / "lipids.sdf"
    sample.write_text("> <LM_ID>\nLMFA00000003\n\n> <NAME>\nPalmitic acid\n\n"
                      "> <ABBREVIATION>\nFA 16:0\n\n> <EXACT_MASS>\n256.24023\n\n"
                      "> <FORMULA>\nC16H32O2\n\n> <CHEBI_ID>\n15756\n\n"
                      "> <INCHI_KEY>\nIPCSVZSSVZVIGE-UHFFFAOYSA-N\n\n$$$$\n", encoding="utf-8")
    library, spectra = load_annotation_database(sample)
    data = sample_data()
    data.var.loc["f1", "mz"] = 256.24023 + ADDUCTS["[M+H]+"]["mass_shift"]
    table = annotate_features(data, library, spectra, adducts=["[M+H]+"])
    accept_annotations(table)
    inputs = annotation_records(data, source="table")
    assert inputs.chebi_id.tolist() == ["15756"]
    assert inputs.inchikey.tolist() == ["IPCSVZSSVZVIGE-UHFFFAOYSA-N"]
    assert map_candidates(inputs, load_ontology(LION)).complete.all()


def test_empirical_background_and_filtering():
    data = sample_data()
    obo = b"format-version: 1.2\n\n[Term]\nid: T:1\nname: PC\n\n[Term]\nid: T:2\nname: PE\n"
    assoc = pd.DataFrame({"feature_id": data.var_names[:10], "term_id": ["T:1"]*5 + ["T:2"]*5})
    ontology = load_ontology(obo, assoc)
    mapping = map_candidates(annotation_records(data), ontology, external=True)
    contrast = pd.DataFrame(dict(foreground=[True]*4 + [False]*10, direction=1), index=data.var_names)
    table, background = analyze(mapping, ontology.names, contrast, directions="all", draws=10000, seed=2)
    assert len(background) == 10
    row = table.iloc[0]
    assert row.hits == 4 and row.term_size == 5 and row.score == 2.
    assert row.p_value == pytest.approx(stats.hypergeom.sf(3, 10, 5, 4))
    assert abs(row.empirical_p - row.p_value) < .01
    assert row.q_value == pytest.approx(2*row.p_value)
    assert len(member_details(dict(mapping=mapping, background=background), row).feature_id.unique()) == 4


def test_lion_webapp_and_persistence(tmp_path):
    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _state, page_analysis
from test_enrichment import sample_data
_state(st)
if st.session_state.data is None:
    st.session_state.data = sample_data()
page_analysis()
""", default_timeout=75).run()
    assert not app.exception
    assert "代谢物富集分析" in [t.label for t in app.tabs]
    assert not any(w.key == "enr_ontology" for w in app.selectbox)
    assert not app.text_input(key="ann_path_enr_obo").value
    app.button(key="enr_preview").click().run()
    assert any("请选择或上传本体文件" in w.value for w in app.warning)
    assert "enrichment_snapshot" not in app.session_state
    app.text_input(key="ann_path_enr_obo").set_value(str(LION)).run()
    app.button(key="enr_preview").click().run()
    assert "results" not in app.session_state.enrichment_snapshot[1]
    app.button(key="enr_run").click().run()
    assert not app.error and not app.exception
    snapshot = app.session_state.enrichment_snapshot[1]
    assert set(snapshot["results"].group) == {"Upregulated", "Downregulated"}
    app.radio(key="enr_plot_type").set_value("柱状图").run()
    app.button(key="enr_write").click().run()
    path = tmp_path / "report.h5ad"
    app.session_state.data.save(path)
    saved = CyESIData.read(path).uns["metabolite_enrichment"]
    assert len(saved["results"]) == len(snapshot["results"])
    assert not member_details(saved, saved["results"].iloc[0]).empty
    app.selectbox(key="enr_mode").set_value("S2IsoMEr 异构体抽样").run()
    for i, method in enumerate(["ora", "ks", "gsea"]):
        control = app.selectbox(key="enr_method")
        control.set_value(control.options[i]).run()
        app.button(key="enr_run").click().run()
        assert not app.exception and not app.error
        report = app.session_state.enrichment_snapshot[1]
        assert json.loads(report["parameters"])["settings"]["method"] == method
        assert report["results"].valid_rounds.max() == 100


def test_independent_obs_groups_and_omnibus_enrichment(tmp_path):
    app = AppTest.from_string("""
import streamlit as st
import numpy as np
from scMM.webapp import _state, page_analysis
from test_enrichment import sample_data
_state(st)
if st.session_state.data is None:
    data = st.session_state.data = sample_data()
    data.obs["dose"] = np.repeat([0, 1, 2, 3], 10)
    data.X[30:] = 1e5
page_analysis()
""", default_timeout=75).run()
    assert not app.exception
    app.text_input(key="ann_path_enr_obo").set_value(str(LION))
    app.selectbox(key="enr_group_key").set_value("dose").run()
    assert app.button(key="enr_run").disabled
    app.multiselect(key="enr_groups_dose").set_value(["2", "0"]).run()
    app.selectbox(key="enr_test_False").set_value("Welch t").run()
    app.button(key="enr_run").click().run()
    assert not app.error and not app.exception
    pair = app.session_state.enrichment_snapshot[1]
    assert json.loads(pair["parameters"])["group_sizes"] == {"2": 10, "0": 10}
    comparison = json.loads(pair["parameters"])["comparison"]
    assert (comparison["group_key"], comparison["group_a"], comparison["group_b"], comparison["test"]) == (
        "dose", "2", "0", "welch")
    assert pair["background"].set_index("feature_id").loc["f1", "direction"] == -1
    assert set(pair["results"].group) == {"Upregulated", "Downregulated"}
    app.multiselect(key="enr_groups_dose").set_value(["2", "0", "1"]).run()
    assert not any(w.key == "enr_direction" for w in app.selectbox)
    assert not any(w.label == "|log2 FC| 下限" for w in app.number_input)
    app.selectbox(key="enr_test_True").set_value("ANOVA").run()
    app.button(key="enr_run").click().run()
    assert not app.error and not app.exception
    multi = app.session_state.enrichment_snapshot[1]
    params = json.loads(multi["parameters"])
    assert params["comparison"]["groups"] == ["2", "0", "1"]
    assert params["group_sizes"] == {"2": 10, "0": 10, "1": 10} and params["n_cells"] == 30
    assert params["comparison"]["test"] == "ANOVA"
    assert params["settings"]["directions"] == "all"
    assert set(multi["results"].group) == {"Selected"}
    assert not {"direction", "log2_fold_change"}.intersection(multi["background"])
    assert multi["background"].foreground.sum() == 10
    app.button(key="enr_write").click().run()
    app.session_state.data.save(tmp_path / "multigroup.h5ad")
    saved = CyESIData.read(tmp_path / "multigroup.h5ad").uns["metabolite_enrichment"]
    assert json.loads(saved["parameters"])["comparison"] == params["comparison"]
    app.selectbox(key="enr_test_True").set_value("Kruskal-Wallis").run()
    app.selectbox(key="enr_mode").set_value("S2IsoMEr 异构体抽样").run()
    for i, method in enumerate(["ks", "gsea"], start=1):
        control = app.selectbox(key="enr_method")
        control.set_value(control.options[i]).run()
        rank = app.selectbox(key="enr_rank_Kruskal-Wallis")
        assert rank.options == ["Kruskal-Wallis H", "−log10(P)"]
        rank.set_value(rank.options[i-1])
        app.button(key="enr_run").click().run()
        assert not app.error and not app.exception
        report = app.session_state.enrichment_snapshot[1]
        assert json.loads(report["parameters"])["settings"]["method"] == method
        assert set(report["results"].group) == {"Ranked"}
        assert report["results"].valid_rounds.max() == 100
        background = report["background"]
        expected = background.statistic if method == "ks" else -np.log10(background.p_value)
        np.testing.assert_allclose(background.rank_score, expected)
