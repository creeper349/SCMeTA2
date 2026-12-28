from io import BytesIO
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from scMM.file.acquisition import read_acquisition_settings
from scMM.trial_ions import (
    _import_rows, _paste, _personal, _personal_path, _preset, _save, ion_defaults,
    ion_snapshot, restore_ions, table_ions,
)
from scMM.trial_ui import Draft


@pytest.fixture(autouse=True)
def personal_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))


def test_acquisition_preserves_polarity_and_scan_range(tmp_path, monkeypatch):
    first, second, third = (tmp_path / name for name in ("positive.mzML", "negative.mzXML", "negative.RAW"))
    first.write_text("""<mzML><spectrum><cvParam accession="MS:1000511" value="2"/>
                        <cvParam accession="MS:1000129"/></spectrum>
                        <spectrum><cvParam accession="MS:1000511" value="1"/>
                        <cvParam accession="MS:1000130"/></spectrum></mzML>""")
    second.write_text('<mzXML><scan msLevel="1" lowMz="80" highMz="900" polarity="-"/></mzXML>')
    third.touch()
    raw = SimpleNamespace(
        RunHeaderEx=SimpleNamespace(FirstSpectrum=1, LastSpectrum=2),
        SelectInstrument=lambda *args: None,
        GetFilterForScanNumber=lambda i: SimpleNamespace(MSOrder=i, Polarity="Negative" if i == 1 else "Positive"),
        GetScanStatsForScanNumber=lambda i: SimpleNamespace(LowMass=200, HighMass=850),
        GetTrailerExtraInformation=lambda i: SimpleNamespace(Labels=[], Values=[]), Dispose=lambda: None,
    )
    monkeypatch.setattr("scMM.file.thermo_raw._load_api",
                        lambda: (SimpleNamespace(FileFactory=lambda p: raw), SimpleNamespace(MS=1)))
    settings = read_acquisition_settings([first, second, third])
    assert [r["polarity"] for r in settings["files"]] == ["+", "-", "-"]
    assert settings["mz_min"] == 80 and settings["mz_max"] == 900
    draft = Draft()
    draft.processing_acquisition = settings
    draft.files = [str(third)]
    ion_defaults(draft)
    assert {row["polarity"] for row in draft.ions} == {"-"}
    draft.result = dict(files={str(first): {}})
    ion_defaults(draft)
    assert draft.result["files"][str(first)]["polarity"] == "+"
    assert {row["polarity"] for row in draft.ions} == {"+"}


def test_control_library_round_trip():
    original = _preset()
    assert len(original["ions"]) == 301
    positive = [r for r in original["ions"] if r["role"] == "background" and r["polarity"] == "+"]
    assert len(positive) == 206 and sum(r["enabled"] for r in positive) == 30
    assert {r["group"] for r in positive if r["enabled"]} == {"Polysiloxane", "PEG"}
    assert not next(r for r in positive if r["name"] == "PEG 17 [M+H]+")["enabled"]
    assert sum(i["evidence"] == "predicted" for i in original["ions"]) == 30
    assert any("Chlorophyll" == i["group"] and i["enabled"] for i in _preset("植物或藻类")["ions"])
    assert not any("Chlorophyll" == i["group"] and i["enabled"] for i in _preset("动物细胞")["ions"])
    draft = Draft()
    restore_ions(draft, original)
    snapshot = ion_snapshot(draft)
    assert snapshot == original
    snapshot["ions"][0]["note"] = "确认"
    snapshot["ions"][0]["enabled"] = False
    snapshot["ppm"] = 4.5
    assert ion_snapshot(draft) == original
    _save("../A", snapshot, True)
    assert _personal_path().is_file()
    assert len(_personal()["libraries"]) == 1
    other = Draft()
    ion_defaults(other)
    assert other.ppm == 4.5 and other.control_library["name"] == "../A"
    assert ion_snapshot(other)["ions"][0]["note"] == "确认"
    assert snapshot["ions"][0] not in other.ions
    _save(None, None, True)
    assert ion_snapshot(Draft()) == original
    restore_ions(draft, json.loads(json.dumps(snapshot)))
    assert ion_snapshot(draft) == snapshot
    for bad in (dict(version=55), dict(version=1, ions=[42]), dict(version=1, ppm=0, ions=[])):
        with pytest.raises(ValueError):
            restore_ions(draft, bad)
    assert ion_snapshot(draft) == snapshot


def test_import_formats_and_merge_modes():
    entries = _paste("100.01，200.02 300.03", "cell", "+")
    assert [r["mz"] for r in entries] == [100.01, 200.02, 300.03]
    rows = _paste("100.01\tA\tX\n200.02\tB\tY", "cell", "+")
    assert rows[0]["name"] == "A" and rows[1]["group"] == "Y"
    assert len(_import_rows(entries, rows, "追加", "+")) == 5
    merged = _import_rows(entries, rows, "合并", "+")
    assert len(merged) == 3 and merged[1]["name"] == "B"
    table = pd.DataFrame(dict(mz=[190, 210], role=["背景离子", "cell"], polarity=["-", "positive"],
                              evidence=["实测确认", None], enabled=[1, 0]))
    imported = table_ions(table, "", "+")
    assert imported[0]["role"] == "background" and imported[0]["evidence"] == "confirmed"
    assert imported[0]["polarity"] == "-" and not imported[1]["enabled"]
    replaced = _import_rows(imported + entries, rows, "替换当前选择", "+")
    assert [r["name"] for r in replaced if r["enabled"]] == ["190.000000", "A", "B"]
    for value in (0, "x", float("inf"), -2):
        with pytest.raises(ValueError):
            table_ions(pd.DataFrame({"mz": [value]}), "cell", "+")


def _app():
    return AppTest.from_string("""
import streamlit as st
from scMM.trial_ui import Draft
from scMM.trial_ions import ion_controls
from scMM.i18n import localize
from scMM.edit_history import toolbar
if "trial_draft" not in st.session_state:
    st.session_state.trial_draft = Draft()
toolbar(localize(st), st.sidebar)
ion_controls(localize(st), st.session_state.trial_draft)
""", default_timeout=20).run()


def test_editor_undo_paste_and_default():
    app = _app()
    assert not app.exception and not app.error
    count = len(app.session_state.trial_draft.ions)
    expected = [r for r in _preset()["ions"] if r["enabled"] and r["polarity"] == "+"]
    assert count == len(expected)
    assert {r["role"] for r in app.session_state.trial_draft.ions} == {"cell", "background"}
    app.button(key="ion_disable_cell").click().run()
    assert {row["role"] for row in app.session_state.trial_draft.ions} == {"background"}
    app.button(key="scmm_undo").click().run()
    assert len(app.session_state.trial_draft.ions) == count
    app.radio(key="ion_mode").set_value("批量粘贴").run()
    app.text_area(key="ion_paste_text").set_value("501.001,Test,Class").run()
    app.button(key="ion_add").click().run()
    assert app.session_state.trial_draft.ions[-1]["name"] == "Test"
    app.text_input[0].set_value("测试预设").run()
    app.checkbox(key="ion_default").set_value(True).run()
    app.button(key="ion_save").click().run()
    assert not app.error and not app.exception
    again = _app()
    assert again.session_state.trial_draft.control_library["name"] == "测试预设"
    assert again.session_state.trial_draft.ions[-1]["name"] == "Test"
    again.button(key="ion_reset").click().run()
    assert _personal()["default"] is None
    assert "测试预设" in _personal()["libraries"]


def test_control_table_with_acquisition_range():
    app = _app()
    draft = app.session_state.trial_draft
    before = ion_snapshot(draft)
    draft.result = dict(files={"A": dict(mz=[760.5851], ref_mz=[760.5851], mz_range=(710., 810.), polarity="+")})
    app.run()
    frame = app.dataframe[0].value
    assert frame.mz.between(710., 810.).all()
    assert "参考离子" in frame.status.values
    key = app.dataframe[0].proto.id.split("-", 2)[2]
    app.session_state[key] = dict(edited_rows={0: dict(name="Spike", evidence="confirmed")},
                                  added_rows=[dict(name="New", mz=788.35, enabled=True)],
                                  deleted_rows=[1])
    app.run()
    assert not app.exception and not app.error
    updated = app.session_state.trial_draft.control_library["ions"]
    assert len(updated) == len(before["ions"])
    assert updated[0] == before["ions"][0]
    assert updated[-1]["name"] == "New"
    assert updated[-1]["role"] == "cell"
    assert next(row for row in updated if row["name"] == "Spike")["evidence"] == "confirmed"
    app.button(key="scmm_undo").click().run()
    assert ion_snapshot(app.session_state.trial_draft) == before


def test_separate_ion_editors_and_bulk_selection():
    app = _app()
    draft = app.session_state.trial_draft
    assert len(app.dataframe) == 2
    cells, background = [item.value for item in app.dataframe]
    assert set(cells.role) == {"cell"} and set(background.role) == {"background"}
    app.multiselect(key="ion_groups_+_cell").set_value(["PC"]).run()
    term = background.loc[background.enabled, "name"].iloc[0].lower()
    app.text_input(key="ion_find_background").set_value(term).run()
    visible = app.dataframe[1].value
    assert set(app.dataframe[0].value.group) == {"PC"}
    assert visible.enabled.any() and visible.name.str.lower().str.contains(term, regex=False).all()
    app.button(key="ion_disable_background").click().run()
    assert not app.dataframe[1].value.enabled.any()
    assert app.dataframe[0].value.enabled.all()
    app.text_input(key="ion_find_background").set_value("").run()
    assert len(app.dataframe[1].value) == len(background)
    assert app.dataframe[1].value.enabled.sum() == background.enabled.sum() - visible.enabled.sum()
    app.button(key="ion_enable_background").click().run()
    assert app.dataframe[1].value.enabled.all()
    assert set(app.dataframe[0].value.group) == {"PC"}
    app.button(key="ion_disable_cell").click().run()
    assert not app.dataframe[0].value.enabled.any()
    assert any(r["role"] == "cell" for r in draft.ions)
    assert not app.exception and not app.error


def test_background_add_reassign_and_cross_table_match():
    app = _app()
    draft = app.session_state.trial_draft
    target = next(row["mz"] for row in draft.ions if row["role"] == "cell")
    draft.result = dict(files={"A": dict(mz=[target], mz_range=(target - .001, target + .001), polarity="+")})
    app.run()
    assert app.dataframe[1].value.empty
    key = app.dataframe[1].proto.id.split("-", 2)[2]
    app.session_state[key] = dict(edited_rows={}, added_rows=[dict(mz=target, name="Conflict")], deleted_rows=[])
    app.run()
    assert not app.exception and not app.error
    assert draft.ions[-1]["role"] == "background"
    assert all("类别冲突" in item.value.status.values for item in app.dataframe)
    app.checkbox(key="ion_limit_cell").uncheck().run()
    assert len(app.dataframe[0].value) > 1 and len(app.dataframe[1].value) == 1
    key = app.dataframe[1].proto.id.split("-", 2)[2]
    app.session_state[key] = dict(edited_rows={0: dict(role="cell")}, added_rows=[], deleted_rows=[])
    app.run()
    assert "Conflict" in app.dataframe[0].value.name.values and app.dataframe[1].value.empty
    app.button(key="scmm_undo").click().run()
    assert "Conflict" in app.dataframe[1].value.name.values


@pytest.mark.parametrize("ext", ["csv", "tsv", "xlsx"])
def test_tabular_import_streamlit(ext):
    file = BytesIO()
    table = pd.DataFrame({"m/z": [452.1], "role": ["cell"], "name": ["Spike"], "evidence": ["confirmed"]})
    if ext == "xlsx":
        with pd.ExcelWriter(file, engine="openpyxl") as writer:
            table.to_excel(writer, sheet_name="test", index=False)
    else:
        file.write(table.to_csv(sep="\t" if ext == "tsv" else ",", index=False).encode("utf-8-sig"))
    app = _app()
    app.radio(key="ion_mode").set_value("表格导入").run()
    app.file_uploader(key="ion_import_table").set_value((f"table.{ext}", file.getvalue(), "application/octet-stream")).run()
    assert not app.exception and not app.error
    app.button(key="ion_add").click().run()
    assert not app.exception and not app.error
    added = app.session_state.trial_draft.ions[-1]
    assert added["name"] == "Spike" and added["role"] == "cell" and added["evidence"] == "confirmed"
