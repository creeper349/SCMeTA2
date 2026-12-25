import csv
from dataclasses import replace
from io import BytesIO, StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
import pytest

from scMM.file import prm


def _settings(**changes):
    settings = prm.PRMSettings("q_exactive_hf", "Positive", 30000, 200000, 100, 1., 0.,
                               "Normalized", (30.,), 1, "Centroid", 10., False)
    return replace(settings, **changes)


def _targets():
    return pd.DataFrame([{"feature_id": "f1", "name": "A, B", "mz": 760.5847219,
                          "charge": 1, "start": 1.25, "stop": 2.5}])


def test_prm_targets_use_current_isotope_flags_and_acquired_msms():
    table = pd.DataFrame([
        ("a", 760.5847, "candidate 1", False, False, False, "MS1"),
        ("a", 760.5847, "selected candidate", False, False, True, "MS1"),
        ("b", 874.123, "unmatched", True, False, False, "unmatched"),
        ("c", 880., "isotope", False, False, False, "MS1"),
        ("d", 900., "filtered", False, False, False, "filtered"),
    ], columns=["feature_id", "observed_mz", "name", "has_msms", "is_isotope", "accepted", "match_level"])
    flags = pd.Series([False, False, True], index=["a", "b", "c"])
    selected = prm.annotation_targets(table, flags)
    assert selected.feature_id.tolist() == ["a"]
    assert selected.name.tolist() == ["selected candidate"]
    assert selected.mz.tolist() == [760.5847]
    all_targets = prm.annotation_targets(table, flags, missing_msms=False, exclude_isotopes=False)
    assert all_targets.feature_id.tolist() == ["a", "b", "c"]
    table["accepted"] = table["accepted"].astype("uint8")
    accepted = prm.annotation_targets(table, flags, missing_msms=False, exclude_isotopes=False, accepted_only=True)
    assert accepted.feature_id.tolist() == ["a"]
    table.at[0, "has_msms"] = True
    assert prm.annotation_targets(table, flags, accepted_only=True).empty


def test_accepted_filter_preserves_feature_identity_and_manual_ms1():
    from scMM.file.qe_method import QExactiveExporter
    from scMM.prm_ui import _new_item, _unaccepted_rows

    exporter = QExactiveExporter()
    ions = pd.DataFrame(dict(feature_id=["a", "b"], mz=[760.58471, 760.58471], name=["A", "B"]))
    a, b = [_new_item(exporter, "pos", ion) for ion in ions.itertuples()]
    manual = replace(_new_item(exporter, "pos"), mz=a.mz)
    ms1 = prm.MethodItem("ms1", settings=exporter.qc_defaults("pos"))
    assert _unaccepted_rows([a, b, manual, ms1], ions.iloc[:1], exporter) == {b.id}
    assert _unaccepted_rows([replace(a, mz=700.)], ions, exporter) == {a.id}


def test_queue_bulk_edits_update_segments_and_shared_ms1_settings():
    from scMM.file.qe_method import QExactiveExporter, method_streams
    from scMM.prm_ui import _apply_table_event, _schedule_preview

    exporter = QExactiveExporter()
    row = prm.MethodItem("a", mz=600., settings=exporter.defaults("pos") | {
        "energy_steps": (("NCE", 30., 6.), ("CE", 40., 6.)),
    })
    plan = dict(rows=[row], qc=prm.MethodItem("qc:settings", settings=exporter.qc_defaults("pos")))
    event = dict(id="a:1", nonce="bulk", edits=[
        dict(id="a:1", field="mz", value=750.5),
        dict(id="a:1", field="polarity", value="Negative"),
        dict(id="a:1", field="energy", value=["NCE", 42]),
        dict(id="a:1", field="duration", value=12),
        dict(id="qc:a:0", field="duration", value=3),
    ])
    _apply_table_event(plan, event, exporter)
    _apply_table_event(plan, event, exporter)
    assert plan["table_versions"] == {"a": 1, "qc:settings": 1}
    timeline = exporter.schedule(plan["rows"], plan["qc"], count="segment", lead=True)
    preview, elapsed = _schedule_preview(exporter, plan["rows"], timeline)
    assert elapsed == 24
    assert [row["scan"] for row in preview if row.get("automatic")] == ["MS1", "MS1"]
    assert [row["duration"] for row in preview if row.get("automatic")] == [3., 3.]
    xml, _ = method_streams(timeline, r"C:\Tune\valid.mstune")
    root = ET.fromstring(xml)
    scans = root.findall(".//ScanEvent")
    assert [scan.findtext("Polarity") for scan in scans] == ["0", "1", "0", "1"]
    assert [scan.findtext("Fragmentation_HCD") for scan in scans] == ["0", "30", "0", "42"]
    assert [mass.findtext("Value") for mass in root.findall("./IncludeMasses/Masses/Mass")] == ["750.50000"] * 2


def test_prm_download_matches_instrument_fields_and_timing():
    with ZipFile(BytesIO(prm.export_prm(_settings(), _targets()))) as bundle:
        ion = next(csv.DictReader(StringIO(bundle.read("targets.csv").decode())))
        assert ion["Mass [m/z]"] == "760.58472"
        assert ion["Compound"] == "f1 - A, B"
        assert ion["NCE"] == "30"
        assert ion["Start [min]"] == ion["End [min]"] == ""
        assert ion["Formula [M]"] == ion["Species"] == ""
        assert b"AGC" not in bundle.read("targets.csv")
    settings = _settings(model="exploris_120", agc=100, scheduled=True, hcd=(10., 20., 30., 40., 50.))
    with ZipFile(BytesIO(prm.export_prm(settings, _targets()))) as bundle:
        ion = next(csv.DictReader(StringIO(bundle.read("targets.csv").decode())))
        assert ion["m/z"] == "760.584722"
        assert ion["t start (min)"] == "1.2500" and ion["t stop (min)"] == "2.5000"
        assert b'"hcd_unit": "NCE"' in bundle.read("acquisition_parameters.json")
    with pytest.raises(ValueError, match="HCD"):
        prm.validate_method(replace(_settings(), hcd=settings.hcd), _targets())
    with pytest.raises(ValueError, match="隔离窗口"):
        prm.validate_method(replace(settings, isolation=25.), _targets())
    with pytest.raises(ValueError, match="采集时间"):
        prm.validate_method(replace(settings, runtime=2.), _targets())
    with pytest.raises(ValueError, match="前体"):
        prm.validate_method(settings, _targets().assign(mz=2200.))


@pytest.mark.parametrize("model", ["q_exactive", "q_exactive_hf", "q_exactive_hfx"])
def test_q_exactive_prm_uses_discrete_absolute_agc(model):
    settings = _settings(model=model, resolution=prm.INSTRUMENTS[model].resolutions[0])
    with ZipFile(BytesIO(prm.export_prm(settings, _targets()))) as bundle:
        parameters = json.loads(bundle.read("acquisition_parameters.json"))
        assert (parameters["agc_mode"], parameters["agc"], parameters["agc_unit"]) == ("Absolute", 200000, "ions")
    for unsupported in (None, 110000, 3000):
        with pytest.raises(ValueError, match="AGC"):
            prm.validate_method(replace(settings, agc=unsupported), _targets())


@pytest.mark.parametrize("model", ["exploris_120", "exploris_240", "exploris_480"])
def test_exploris_tms2_exports_standard_or_normalized_agc(model):
    settings = _settings(model=model, agc=None)
    for agc, mode, unit in [(None, "Standard", None), (.001, "Custom", "%"), (3000., "Custom", "%")]:
        with ZipFile(BytesIO(prm.export_prm(replace(settings, agc=agc), _targets()))) as bundle:
            parameters = json.loads(bundle.read("acquisition_parameters.json"))
            assert (parameters["agc_mode"], parameters["agc"], parameters["agc_unit"]) == (mode, agc, unit)
    for unsupported in (0., 3000.001, 100000.):
        with pytest.raises(ValueError, match="AGC"):
            prm.validate_method(replace(settings, agc=unsupported), _targets())


def test_exploris_native_package_edits_template_and_requires_vendor_validation(monkeypatch):
    settings = _settings(model="exploris_480", agc=100, hcd=(20., 30., 40.), scheduled=True)
    monkeypatch.setattr(prm.shutil, "which", lambda _: "XmlMethodChanger.exe")
    calls = []

    def vendor(args, **opts):
        calls.append(args)
        if args[1] == "--validate":
            assert Path(args[2]).read_bytes() == b"vendor method"
            return SimpleNamespace(returncode=0, stdout=b"No Validation Errors Detected", stderr=b"")
        assert Path(args[2]).read_bytes() == b"template"
        xml = ET.parse(args[4]).getroot()
        scan = xml.find("./Modification/Experiment[@ExperimentIndex='2']/TMSnScan")
        assert scan.findtext("OrbitrapResolution") == "R30K"
        assert scan.find("AgcTarget") is None
        assert scan.findtext("CollisionEnergies") == "20,30,40"
        assert scan.findtext("MassList/MassListRecord/EndTime") == "2.5000"
        assert scan.find("MassList").attrib == {"Append": "false", "TimeMode": "StartEndTime"}
        Path(args[6]).write_bytes(b"vendor method")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(prm.subprocess, "run", vendor)
    assert prm.build_exploris_method(b"template", settings, _targets(), 2, "4.4") == b"vendor method"
    assert len(calls) == 2 and calls[0][-2:] == ["--model=OrbitrapExploris480", "--version=4.4"]


def test_qe_native_method_uses_row_parameters_and_timing(monkeypatch):
    from scMM.file.qe_method import QExactiveExporter, method_streams
    from scMM.file.prm import MethodItem

    exporter = QExactiveExporter()

    def row(id, mz=None, **changes):
        return MethodItem(id, mz=mz, settings=exporter.defaults("pos") | changes)

    rows = [
        row("ms1", scan="MS1", duration=6., scan_max=1200.),
        row("low", 760.5851, duration=12., energy=20.),
        row("high", 760.5851, duration=12., energy=40., energy_unit="CE",
            polarity="Negative", spectrum="Centroid", resolution=35000, first_mass=75.),
        row("aif", scan="AIF", duration=6., isolation_mode="bounds", isolation_min=500., isolation_max=800.),
    ]
    xml, summary = method_streams(rows, r"C:\Tune\valid.mstune")
    root = ET.fromstring(xml)
    scans = root.findall(".//ScanEvent")
    assert [float(scan.findtext("End")) for scan in scans] == [.1, .3, .5, .6]
    assert scans[0].findtext("Fragmentation_HCD") == "0"
    assert scans[0].findtext("Last_mass") == "1200"
    assert scans[2].findtext("Resolution") == "35000"
    assert scans[2].findtext("Polarity") == "1"
    assert scans[2].findtext("Spectrum_data_type") == "1"
    assert scans[2].findtext("DD_first_mass") == "75"
    assert scans[2].find("Fragmentation_HCD").get("EnergyType") == "absolute"
    assert scans[3].findtext("Isolation_high") == "300"
    masses = root.findall("./IncludeMasses/Masses/Mass")
    assert [mass.findtext("Value") for mass in masses] == ["760.58510", "760.58510", "650.00000"]
    assert [float(mass.findtext("Start")) for mass in masses] == [.1, .3, .5]
    assert "CE 40" in summary
    with pytest.raises(ValueError, match="PRM 前体"):
        method_streams([row("empty")], r"C:\Tune\valid.mstune")

    monkeypatch.setattr("scMM.file.qe_method._write_method", lambda data, summary: b"meth")
    assert exporter.build(rows, tune_file=r"C:\Tune\valid.mstune") == b"meth"


def test_method_exporter_registry_accepts_external_model():
    from scMM.plugins import Plugin, PluginRegistry

    registry = PluginRegistry()
    plugin = Plugin("sample")
    exporter = SimpleNamespace(label="Sample instrument")
    plugin.method_exporter("sample_model", exporter)
    registry.add(plugin)
    assert list(registry.method_exporters()) == ["q_exactive", "sample_model"]
    assert registry.method_exporters()["sample_model"] is exporter
    registry.remove("sample")
    assert list(registry.method_exporters()) == ["q_exactive"]


def test_qe_qc_counts_groups_or_segments_and_reuses_manual_scans():
    from scMM.file.prm import MethodItem
    from scMM.file.qe_method import QExactiveExporter, acquisition_schedule, method_streams
    from scMM.prm_ui import _schedule_preview

    qe = QExactiveExporter()
    qc = MethodItem("qc:settings", settings=qe.qc_defaults("pos"))
    a = MethodItem("a", mz=760.5851, settings=qe.defaults("pos") | {
        "energy_steps": (("NCE", 20., 10.), ("CE", 25., 10.)),
    })
    b = MethodItem("b", mz=874.7863, settings=qe.defaults("pos") | {
        "energy_steps": (("NCE", 30., 10.), ("CE", 35., 10.)),
    })
    skipped = replace(b, id="off", enabled=False)
    rows = (a, skipped, b)
    schedule = acquisition_schedule(rows, qc, count="group", lead=True, tail=True)
    assert [item.id for item in schedule if item.enabled] == ["qc:lead", "a:0", "a:1", "qc:a:1", "b:0", "b:1", "qc:tail"]

    schedule = acquisition_schedule(rows, qc, count="segment", every=1)
    assert [item.id for item in schedule if item.enabled] == ["a:0", "qc:a:0", "a:1", "qc:a:1", "b:0", "qc:b:0", "b:1"]
    preview, elapsed = _schedule_preview(qe, rows, schedule)
    assert elapsed == 55 and next(row for row in preview if row["id"] == "a")["force_open"]
    assert next(row for row in preview if row["id"] == "qc:a:0")["timing"] == "10–15"
    xml, _ = method_streams(schedule, r"C:\Tune\valid.mstune")
    scans = ET.fromstring(xml).findall(".//ScanEvent")
    assert [int(scan.findtext("Fragmentation_HCD")) for scan in scans] == [20, 0, 25, 0, 30, 0, 35]
    assert scans[2].find("Fragmentation_HCD").get("EnergyType") == "absolute"

    manual = tuple(replace(qc, id=id) for id in ("manual-start", "manual-mid", "manual-end"))
    schedule = acquisition_schedule((manual[0], a, manual[1], b, manual[2]), qc, lead=True, tail=True)
    assert [item.id for item in schedule] == ["manual-start", "a:0", "a:1", "manual-mid", "b:0", "b:1", "manual-end"]
    assert acquisition_schedule((manual[0],), qc, lead=True, tail=True) == (manual[0],)


def test_prm_dialog_edits_each_row_and_builds_current_queue(monkeypatch):
    from streamlit.testing.v1 import AppTest

    build_calls = []

    def build(self, rows, **options):
        build_calls.append((rows, options))
        return b"fixture meth"

    monkeypatch.setattr("scMM.file.qe_method.QExactiveExporter.build", build)
    app = AppTest.from_string("""
import pandas as pd
from scMM.prm_ui import prm_dialog
import streamlit as st
if "fixture" not in st.session_state:
    rows = pd.DataFrame([
        dict(feature_id="a", observed_mz=760.5847, name="A", accepted=True,
             match_level="MS1", is_isotope=False, has_msms=False),
        dict(feature_id="b", observed_mz=880.7863, name="B", accepted=False,
             match_level="MS1", is_isotope=False, has_msms=False),
    ])
    st.session_state.fixture = {"table": rows}
prm_dialog(st, st.session_state.fixture, None)
""").run()

    assert not app.exception
    assert app.selectbox(key="ann_prm_model").options == ["Q Exactive"]
    plan = app.session_state.ann_prm_plans["q_exactive"]
    prefix = f"ann_prm_q_exactive_{plan['key']}"
    first, second = [row.id for row in plan["rows"]]
    app.checkbox(key=f"{prefix}_accepted").check().run()
    app.button(key="ann_prm_build").click().run()
    assert [item.id for item in build_calls[-1][0]] == [first]
    app.checkbox(key=f"{prefix}_accepted").uncheck().run()
    assert not app.get("download_button")
    assert all(item.enabled for item in plan["rows"])
    assert app.selectbox(key=f"{prefix}_{first}_spectrum").value == "Profile"
    isolation = f"{prefix}_{first}_PRM_iso"
    assert app.number_input(key=f"{isolation}_center").value == pytest.approx(760.5847)
    app.number_input(key=f"{isolation}_width").set_value(2.).run()
    assert app.number_input(key=f"{isolation}_min").value == pytest.approx(759.5847)
    app.number_input(key=f"{isolation}_max").set_value(762.5847).run()
    assert app.number_input(key=f"{isolation}_center").value == pytest.approx(761.0847)
    assert app.number_input(key=f"{isolation}_width").value == pytest.approx(3.)
    app.number_input(key=f"{prefix}_{first}_energy").set_value(22.).run()
    app.session_state[f"{prefix}_table"] = {
        "id": second, "edits": [{"id": second, "field": "mz", "value": 760.5847}], "nonce": "select-second",
    }
    app.run()
    assert not app.exception
    assert app.number_input(key=f"{prefix}_{second}_energy").value == 30.
    app.number_input(key=f"{prefix}_{second}_energy").set_value(44.).run()
    next(button for button in app.button if button.label == "复制所选项").click().run()
    plan = app.session_state.ann_prm_plans["q_exactive"]
    assert [row.settings["energy"] for row in plan["rows"]] == [22., 44., 44.]
    copied = plan["selected"]
    app.selectbox(key=f"{prefix}_{copied}_scan").set_value("MS1").run()
    assert not app.exception
    assert app.number_input(key=f"{prefix}_{copied}_energy").proto.disabled
    assert app.number_input(key=f"{prefix}_{copied}_MS1_iso_center").proto.disabled
    next(button for button in app.button if button.label == "在上方插入").click().run()
    plan = app.session_state.ann_prm_plans["q_exactive"]
    assert plan["rows"][2].id == plan["selected"] and plan["rows"][2].mz is None
    next(button for button in app.button if button.label == "删除所选项").click().run()
    app.text_input(key="ann_prm_q_exactive_tune").set_value(r"C:\Tune\valid.mstune")
    app.button(key="ann_prm_build").click().run()
    assert not app.exception and app.get("download_button")
    items, settings = build_calls[-1]
    assert len(items) == 3 and items[0].mz == items[1].mz
    assert [item.settings["scan"] for item in items] == ["PRM", "PRM", "MS1"]
    assert settings == {"tune_file": r"C:\Tune\valid.mstune"}
    app.number_input(key=f"{prefix}_{copied}_duration").set_value(15.).run()
    assert not app.get("download_button")

    app.session_state[f"{prefix}_table"] = {"id": first, "nonce": "select-first"}
    app.run()
    editor = app.get("dataframe")[0]
    app.button(key=f"{prefix}_{first}_energies_apply").click()
    states = app._tree.get_widget_states()
    state = next((value for value in states.widgets if value.id == editor.proto.id), None)
    if state is None:
        state = states.widgets.add()
        state.id = editor.proto.id
    state.string_value = json.dumps({"edited_rows": {}, "deleted_rows": [], "added_rows": [
        {"unit": "CE", "energy": 35., "seconds": 8.},
    ]})
    app._run(widget_state=states)
    assert not app.exception
    assert app.session_state.ann_prm_plans["q_exactive"]["rows"][0].settings["energy_steps"] == (
        ("NCE", 22., 30.), ("CE", 35., 8.),
    )
    app.checkbox(key=f"{prefix}_qc_enabled").check().run()
    assert app.selectbox(key=f"{prefix}_qc_count").value == "segment"
    app.number_input(key=f"{prefix}_qc_item_duration").set_value(7.5).run()
    app.checkbox(key=f"{prefix}_qc_lead").check().run()
    app.button(key="ann_prm_build").click().run()
    assert not app.exception and app.get("download_button")
    items, _ = build_calls[-1]
    assert [item.settings["duration"] for item in items if item.id.startswith("qc:")] == [7.5] * 3
    assert [item.settings["scan"] for item in items] == ["MS1", "PRM", "MS1", "PRM", "MS1", "PRM", "MS1"]
    assert [(item.settings["energy_unit"], item.settings["energy"]) for item in items if item.settings["scan"] == "PRM"] == [
        ("NCE", 22.), ("CE", 35.), ("NCE", 44.),
    ]
