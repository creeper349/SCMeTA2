"""Q Exactive acquisition settings and CommonCore method export."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree as ET

from .prm import INSTRUMENTS


_DEVICE = "Thermo Exactive"
_QE = INSTRUMENTS["q_exactive"]
_SCAN_TYPES = ("MS1", "PRM", "AIF")
_POLARITY = {"Positive": 0, "Negative": 1}
_SPECTRUM = {"Profile": 0, "Centroid": 1}
_ENERGY = {"NCE": "normalized", "CE": "absolute"}


def energy_steps(settings):
    return settings.get("energy_steps") or ((settings["energy_unit"], settings["energy"], settings["duration"]),)


def _replace_energy_steps(settings, steps):
    unit, energy, duration = steps[0]
    return settings | dict(energy_steps=steps, energy_unit=unit, energy=energy, duration=duration,
                           energy_revision=settings.get("energy_revision", 0) + 1)


def expand_acquisition(item):
    """Expand a PRM precursor into independent consecutive acquisition segments."""
    p = item.settings
    steps = p.get("energy_steps") if p["scan"] == "PRM" else None
    if not steps:
        return (item,)
    shared = {key: value for key, value in p.items() if key != "energy_steps"}
    return tuple(replace(item, id=f"{item.id}:{i}" if len(steps) > 1 else item.id,
                         settings=shared | dict(energy_unit=unit, energy=energy, duration=duration))
                 for i, (unit, energy, duration) in enumerate(steps))


def acquisition_schedule(items, qc_item=None, *, count="group", every=1, lead=False, tail=False):
    """Return the complete ordered schedule, including disabled rows for the preview."""
    queue = []
    for item in items:
        group = expand_acquisition(item)
        is_prm = item.enabled and item.settings["scan"] == "PRM"
        queue.extend((segment, is_prm and (count == "segment" or index == len(group) - 1))
                     for index, segment in enumerate(group))
    numbered = [(index, segment) for index, (segment, _) in enumerate(queue) if segment.enabled]
    total = sum(checkpoint for _, checkpoint in queue)
    if qc_item is None or total == 0:
        return tuple(segment for segment, _ in queue)

    def auto(position):
        return replace(qc_item, id=f"qc:{position}")

    insertions = {}
    checkpoints = 0
    for (index, segment), (_, following) in zip(numbered, numbered[1:]):
        checkpoint = queue[index][1]
        checkpoints += checkpoint
        if (checkpoint and checkpoints % every == 0 and checkpoints < total
                and following.settings["scan"] != "MS1"):
            insertions[index] = auto(segment.id)

    schedule = [auto("lead")] if lead and numbered[0][1].settings["scan"] != "MS1" else []
    for index, (segment, _) in enumerate(queue):
        schedule.append(segment)
        if index in insertions:
            schedule.append(insertions[index])
    if tail and numbered[-1][1].settings["scan"] != "MS1":
        schedule.append(auto("tail"))
    return tuple(schedule)


def _decimal(value):
    return format(Decimal(str(value)).normalize(), "f")


def _minutes(seconds):
    return format(seconds / 60, ".6f")


def _value(node, tag, value):
    node.find(tag).text = _decimal(value) if isinstance(value, (int, float, Decimal)) else value


def _time(node, tag, seconds, *, at=None):
    field = ET.Element(tag, unit="min", FullInternalName="decimal")
    field.text = _minutes(seconds)
    if at is None:
        node.append(field)
    else:
        node.insert(at, field)


def _isolation(item):
    """Return the isolation center and full width sent to the instrument."""
    p = item.settings
    if p["isolation_mode"] == "bounds":
        if p["isolation_min"] is None or p["isolation_max"] is None:
            return None, None
        lo, hi = Decimal(str(p["isolation_min"])), Decimal(str(p["isolation_max"]))
        return float((lo + hi) / 2), float(hi - lo)
    center = p["isolation_center"] if p["isolation_center"] is not None else item.mz
    return center, p["isolation_width"]


def _edit_isolation(st, columns, item, p, key, *, disabled):
    state = st.session_state
    labels = {"center": "隔离中心 m/z", "width": "隔离全宽（Th）",
              "min": "隔离下限 m/z", "max": "隔离上限 m/z"}
    fields = {name: f"{key}_iso_{name}" for name in labels}
    edit_key = f"{key}_iso_edit"

    def changed(field):
        state[edit_key] = field

    edited = state.pop(edit_key, None)
    if edited in {"min", "max"}:
        p.update(isolation_mode="bounds", isolation_min=state[fields["min"]], isolation_max=state[fields["max"]])
    elif edited in {"center", "width"}:
        center = state[fields["center"]]
        if edited == "width" and p["isolation_mode"] == "center" and p["isolation_center"] is None:
            center = None
        p.update(isolation_mode="center", isolation_center=center, isolation_width=state[fields["width"]])
    center, width = _isolation(replace(item, settings=p))
    if p["isolation_mode"] == "bounds":
        lo, hi = p["isolation_min"], p["isolation_max"]
    elif center is None or width is None:
        lo = hi = None
    else:
        mid, half = Decimal(str(center)), Decimal(str(width)) / 2
        lo, hi = float(mid - half), float(mid + half)

    for (field, widget), value in zip(fields.items(), (center, width, lo, hi)):
        state[widget] = value
    for column, (field, widget) in zip(columns, fields.items()):
        column.number_input(labels[field], value=None, format="%.6f", key=widget, disabled=disabled,
                            on_change=changed, args=(field,))


def _validate_item(item):
    p = item.settings
    if p["scan"] not in _SCAN_TYPES or p["polarity"] not in _POLARITY or p["spectrum"] not in _SPECTRUM:
        raise ValueError("扫描类型、极性或谱图类型无效。")
    if p["resolution"] not in _QE.resolutions or p["agc"] not in _QE.agc_targets:
        raise ValueError("分辨率或 AGC Target 超出机型可选范围。")
    if not (1 <= p["max_it"] <= _QE.max_it and 1 <= p["microscans"] <= 10
            and .6 <= p["duration"] <= _QE.time_max * 60):
        raise ValueError("请检查最大注入时间、微扫描次数和采集时长。")
    if p["scan"] == "MS1":
        start, stop = p["scan_min"], p["scan_max"]
        if not (50 <= start <= 2500 and start < stop <= _QE.precursor_range[1] and stop <= 15 * start):
            raise ValueError("请检查 MS1 扫描范围，上限最多为下限的 15 倍。")
        return
    first = p["first_mass"]
    if first != 0 and not _QE.fragment_range[0] <= first <= _QE.fragment_range[1]:
        raise ValueError("MS/MS 首质量可设为自动（0）或 50–2000 m/z。")
    if p["energy_unit"] not in _ENERGY or not 10 <= p["energy"] <= 200:
        raise ValueError("碰撞能量须在 10–200 范围内。")
    if p["scan"] == "PRM" and (item.mz is None or not 50 <= item.mz <= _QE.precursor_range[1]):
        raise ValueError("请在表格中填入有效的 PRM 前体 m/z。")
    center, width = _isolation(item)
    if (center is None or width is None or not .4 <= width <= _QE.isolation_limit(first or None)
            or not 50 <= center - width / 2 < center + width / 2 <= _QE.precursor_range[1]):
        raise ValueError("请检查隔离中心与隔离全宽，或隔离范围的上下限。")
    if p["scan"] == "PRM" and not center - width / 2 <= item.mz <= center + width / 2:
        raise ValueError("PRM 前体 m/z 必须落在隔离范围内。")


def method_streams(items, tune_file):
    """Build the Deukalion XML data stream and its human-readable summary."""
    items = tuple(segment for item in items if item.enabled for segment in expand_acquisition(item))
    if not items:
        raise ValueError("请启用至少一个采集项。")
    tune_file = tune_file.strip().strip('"')
    tune_path = PureWindowsPath(tune_file)
    if not tune_path.is_absolute() or tune_path.suffix.lower() != ".mstune" or any(ord(char) < 32 for char in tune_file):
        raise ValueError("请指定采集电脑上的绝对 .mstune 文件路径。")

    root = ET.parse(Path(__file__).with_name("qe_template.xml")).getroot()
    root.set("date", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"))
    root.set("guid", str(uuid4()))
    segment = root.find("./Segments/Segment")
    template = dict(zip(("MS1", "PRM"), segment.findall("ScanEvent")))
    for event in template.values():
        segment.remove(event)
    masses = root.find("./IncludeMasses/Masses")
    _value(root.find("Tunefiles"), "InitialTuneFile", tune_file)

    seconds = Decimal(0)
    lines = ["Q Exactive | SCMeTA acquisition method", f"Tune file: {tune_file}", ""]
    for index, item in enumerate(items, 1):
        try:
            _validate_item(item)
        except ValueError as exc:
            raise ValueError(f"采集项 {index}：{exc}") from exc
        p = item.settings
        stop = seconds + Decimal(str(p["duration"]))
        is_ms1 = p["scan"] == "MS1"
        scan = deepcopy(template["MS1" if is_ms1 else "PRM"])
        scan.set("id", str(index))
        segment.insert(index - 1, scan)
        if seconds:
            _time(scan, "Start", seconds, at=1)
        _time(scan, "End", stop, at=2 if seconds else 1)
        for field, value in {
            "Resolution": p["resolution"],
            "Max_inject_time": p["max_it"], "AGC_target": p["agc"], "Microscans": p["microscans"],
            "Polarity": _POLARITY[p["polarity"]], "Spectrum_data_type": _SPECTRUM[p["spectrum"]],
        }.items():
            _value(scan, field, value)
        lines += [f"{index}. {p['scan']}  {_decimal(seconds)}–{_decimal(stop)} s  {item.name}",
                  f"   {p['polarity']} / {p['spectrum']}, resolution {p['resolution']}, "
                  f"AGC {p['agc']}, max IT {p['max_it']} ms, microscans {p['microscans']}"]
        if is_ms1:
            _value(scan, "Master_id", index)
            _value(scan, "First_mass", p["scan_min"])
            _value(scan, "Last_mass", p["scan_max"])
            _value(scan, "Isolation_low", p["scan_min"])
            _value(scan, "Isolation_high", p["scan_max"])
            lines.append(f"   Scan m/z {p['scan_min']:g}–{p['scan_max']:g}")
        else:
            center, width = _isolation(item)
            _value(scan, "DD_first_mass", p["first_mass"])
            _value(scan, "Isolation_high", width)
            _value(scan, "Fragmentation_HCD", p["energy"])
            scan.find("Fragmentation_HCD").set("EnergyType", _ENERGY[p["energy_unit"]])
            mass = ET.SubElement(masses, "Mass", id=str(len(masses) + 1))
            ET.SubElement(mass, "Value", unit="m/z", FullInternalName="decimal").text = f"{center:.5f}"
            ET.SubElement(mass, "Polarity").text = str(_POLARITY[p["polarity"]])
            if len(items) > 1:
                _time(mass, "Start", seconds)
                _time(mass, "End", stop)
            actual_center = float(f"{center:.5f}")
            precursor = f"precursor {item.mz:.6f}, " if p["scan"] == "PRM" else ""
            first = f"{p['first_mass']:g}" if p["first_mass"] else "Auto"
            lines.append(f"   Fragment scan: first m/z {first}, upper m/z Auto")
            lines.append(f"   {precursor}isolation center {actual_center:.5f}, width {width:g} Th, "
                         f"{p['energy_unit']} {p['energy']:g}")
        seconds = stop

    if seconds > _QE.time_max * 60:
        raise ValueError("采集项的总时长超出机型限制。")
    segment.find("Length").text = _minutes(seconds)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), "\r\n".join(lines) + "\r\n"


def _write_method(data, summary):
    from .thermo_raw import _load_api

    try:
        _load_api()
        from System import Array, Byte
        from ThermoFisher.CommonCore.Data.Business import (
            DeviceMethodFactory, InstrumentMethodReaderFactory, InstrumentMethodWriterFactory,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("生成 .meth 需要可用的 Thermo RAW 读取组件和 pythonnet。") from exc

    with TemporaryDirectory(prefix="scmm_qe_") as temporary:
        path = Path(temporary) / "SCMeTA_QE.meth"
        writer = InstrumentMethodWriterFactory.CreateInstrumentMethodWriter()
        device = DeviceMethodFactory.CreateDeviceMethod(None)
        streams = device.GetStreamBytes()
        streams.Clear()
        streams["Data"] = Array[Byte](data)
        device.MethodText = summary
        writer.GetDevices()[_DEVICE] = device
        writer.UpdateFileHeaderDescription("SCMeTA Q Exactive acquisition method")
        if not writer.SaveAs(str(path)) or writer.HasError:
            raise RuntimeError(f"Thermo 方法文件写入失败：{writer.ErrorMessage}")
        result = InstrumentMethodReaderFactory.ReadFile(str(path))
        if not result.IsOpen or result.IsError or result.Devices.Count != 1 or not result.Devices.ContainsKey(_DEVICE):
            raise RuntimeError("无法回读生成的 Q Exactive 方法文件。")
        verified = result.Devices[_DEVICE]
        if verified.MethodText != summary or bytes(verified.StreamBytes["Data"]) != data:
            raise RuntimeError("方法文件回读结果与采集设置不一致。")
        return path.read_bytes()


class QExactiveExporter:
    label = "Q Exactive"
    manual = _QE.manual
    schedule = staticmethod(acquisition_schedule)
    table_limits = {"mz": _QE.precursor_range, "duration": (.6, _QE.time_max * 60), "energy": _QE.hcd_range[:2]}

    def defaults(self, polarity):
        return dict(scan="PRM", polarity="Negative" if polarity == "neg" else "Positive",
                    resolution=17500, max_it=100, agc=200000, microscans=1, spectrum="Profile",
                    duration=30., energy_unit="NCE", energy=30., scan_min=100., scan_max=1200., first_mass=100.,
                    isolation_mode="center", isolation_center=None, isolation_width=1.,
                    isolation_min=100., isolation_max=700.)

    def method_settings(self, st, key):
        return {"tune_file": st.text_input("采集电脑上的 Tune 文件", key=f"{key}_tune",
                                          placeholder=r"C:\Xcalibur\methods\example.mstune")}

    def qc_defaults(self, polarity):
        return self.defaults(polarity) | dict(scan="MS1", duration=5., agc=1000000)

    def insertion_settings(self, st, item, key):
        from scMM.i18n import tr

        p = dict(item.settings)
        a, b = st.columns(2)
        p["duration"] = a.number_input("MS1 采集时长（s）", .6, _QE.time_max * 60, p["duration"], step=1.,
                                       key=f"{key}_duration")
        p["polarity"] = b.selectbox("离子极性", list(_POLARITY), index=list(_POLARITY).index(p["polarity"]),
                                    format_func=lambda value: tr({"Positive": "正离子", "Negative": "负离子"}[value]),
                                    key=f"{key}_polarity")
        a, b = st.columns(2)
        p["scan_min"] = a.number_input("扫描下限 m/z", 50., 2500., p["scan_min"], key=f"{key}_scan_min")
        p["scan_max"] = b.number_input("扫描上限 m/z", 50.4, _QE.precursor_range[1], p["scan_max"], key=f"{key}_scan_max")
        a, b = st.columns(2)
        p["resolution"] = a.selectbox("分辨率 @ m/z 200", _QE.resolutions, index=_QE.resolutions.index(p["resolution"]),
                                      key=f"{key}_resolution")
        p["agc"] = b.selectbox("AGC Target", _QE.agc_targets, index=_QE.agc_targets.index(p["agc"]), key=f"{key}_agc")
        a, b, c = st.columns(3)
        p["max_it"] = a.number_input("最大注入时间（ms）", 1, _QE.max_it, p["max_it"], key=f"{key}_it")
        p["microscans"] = b.number_input("微扫描次数", 1, 10, p["microscans"], key=f"{key}_microscans")
        p["spectrum"] = c.selectbox("谱图类型", list(_SPECTRUM), index=list(_SPECTRUM).index(p["spectrum"]),
                                    key=f"{key}_spectrum")
        return p

    def table_edit(self, item, changes, *, step_index=None):
        p = dict(item.settings)
        if (polarity := changes.get("polarity")) in _POLARITY:
            p["polarity"] = polarity
        steps = energy_steps(p) if p["scan"] == "PRM" else ()
        if step_index is None and len(steps) > 1:
            return replace(item, settings=p)
        if step_index is not None and not 0 <= step_index < len(steps):
            return item
        unit, energy, duration = steps[step_index or 0] if steps else (p["energy_unit"], p["energy"], p["duration"])
        if isinstance(seconds := changes.get("duration"), (int, float)) and .6 <= seconds <= _QE.time_max * 60:
            duration = float(seconds)
        if p["scan"] != "MS1" and isinstance(collision := changes.get("energy"), list) and len(collision) == 2:
            incoming_unit, incoming_energy = collision
            if incoming_unit in _ENERGY and isinstance(incoming_energy, (int, float)) and 10 <= incoming_energy <= 200:
                unit, energy = incoming_unit, float(incoming_energy)
        if steps and "energy_steps" in p:
            position = step_index or 0
            p["energy_steps"] = steps[:position] + ((unit, energy, duration),) + steps[position + 1:]
        if not step_index:
            p.update(energy_unit=unit, energy=energy, duration=duration)
        return replace(item, settings=p)

    def remove_segment(self, item, index):
        steps = energy_steps(item.settings)
        return replace(item, settings=_replace_energy_steps(item.settings, steps[:index] + steps[index + 1:]))

    def edit_energies(self, st, item, key):
        import pandas as pd
        from scMM.i18n import tr

        p = item.settings
        steps = energy_steps(p)
        with st.popover("多能量设置", width="stretch"):
            st.caption("每行生成一个独立的 PRM 采集段，按表格顺序运行。")
            edited = st.data_editor(pd.DataFrame(steps, columns=["unit", "energy", "seconds"]),
                                    num_rows="dynamic", hide_index=True, height=160,
                                    key=f"{key}_{hash(steps)}", column_config={
                                        "unit": st.column_config.SelectboxColumn("CE / NCE", options=list(_ENERGY),
                                                                                required=True, default=p["energy_unit"]),
                                        "energy": st.column_config.NumberColumn(tr("碰撞能量"), min_value=10.,
                                                                               max_value=200., required=True, default=30.),
                                        "seconds": st.column_config.NumberColumn(tr("采集时长（s）"), min_value=.6,
                                                                                required=True, default=p["duration"]),
                                    })
            if st.button("应用能量列表", key=f"{key}_apply"):
                if edited.empty or edited.isna().any().any():
                    st.error("请至少填写一行完整的能量类型、能量值和采集时长。")
                    return p
                steps = tuple((unit, float(energy), float(seconds))
                              for unit, energy, seconds in edited.itertuples(index=False, name=None))
                return _replace_energy_steps(p, steps)
        return p

    def item_settings(self, st, item, key, *, step_index=None, fixed_scan=False):
        from scMM.i18n import tr

        p = dict(item.settings)
        a, b, c, d, e, f = st.columns(6)
        step_selected = (step_index is not None and p["scan"] == "PRM"
                         and len(energy_steps(p)) > max(1, step_index))
        scan = a.selectbox("扫描类型", _SCAN_TYPES, index=_SCAN_TYPES.index(p["scan"]), key=f"{key}_scan",
                           disabled=fixed_scan or step_selected)
        if scan != p["scan"] and scan in {"AIF", "PRM"}:
            p["isolation_mode"] = "bounds" if scan == "AIF" else "center"
        p["scan"] = scan
        is_ms1 = scan == "MS1"
        steps = energy_steps(p) if scan == "PRM" else ()
        group_selected = len(steps) > 1 and not step_selected
        if step_selected:
            energy_key = f"{key}_step_{step_index}_{p.get('energy_revision', 0)}"
            unit, energy, duration = steps[step_index]
        else:
            energy_key = f"{key}_energy_rev_{p['energy_revision']}" if p.get("energy_revision") else key
            unit, energy, duration = p["energy_unit"], p["energy"], p["duration"]
        p["polarity"] = b.selectbox("离子极性", list(_POLARITY), index=list(_POLARITY).index(p["polarity"]),
                                    format_func=lambda value: tr({"Positive": "正离子", "Negative": "负离子"}[value]),
                                    key=f"{key}_polarity", disabled=step_selected)
        p["resolution"] = c.selectbox("分辨率 @ m/z 200", _QE.resolutions, index=_QE.resolutions.index(p["resolution"]),
                                      key=f"{key}_resolution", disabled=step_selected)
        p["spectrum"] = d.selectbox("谱图类型", list(_SPECTRUM), index=list(_SPECTRUM).index(p["spectrum"]),
                                    key=f"{key}_spectrum", disabled=step_selected)
        if group_selected:
            e.text_input("采集时长（s）", f"{sum(step[2] for step in steps):g}", disabled=True,
                         key=f"{key}_group_duration_{hash(steps)}")
            f.text_input("碰撞能量类型", " / ".join(dict.fromkeys(step[0] for step in steps)), disabled=True,
                         key=f"{key}_group_energy_unit_{hash(steps)}")
        else:
            duration = e.number_input("采集时长（s）", .6, _QE.time_max * 60, duration, step=1.,
                                      key=f"{energy_key}_duration")
            unit = f.selectbox("碰撞能量类型", list(_ENERGY), index=list(_ENERGY).index(unit),
                               key=f"{energy_key}_energy_unit", disabled=is_ms1)
        a, b, c, d, e, f = st.columns(6)
        p["max_it"] = a.number_input("最大注入时间（ms）", 1, _QE.max_it, p["max_it"], key=f"{key}_it",
                                      disabled=step_selected)
        p["agc"] = b.selectbox("AGC Target", _QE.agc_targets, index=_QE.agc_targets.index(p["agc"]), key=f"{key}_agc",
                               disabled=step_selected)
        p["microscans"] = c.number_input("微扫描次数", 1, 10, p["microscans"], key=f"{key}_microscans",
                                         disabled=step_selected)
        if is_ms1:
            p["scan_min"] = d.number_input("扫描下限 m/z", 50., 2500., p["scan_min"], key=f"{key}_scan_min")
            p["scan_max"] = e.number_input("扫描上限 m/z", 50.4, _QE.precursor_range[1], p["scan_max"],
                                           key=f"{key}_scan_max")
        else:
            p["first_mass"] = d.number_input("MS/MS 首质量（0 为自动）", 0., _QE.fragment_range[1], p["first_mass"],
                                             key=f"{key}_first_mass", disabled=step_selected)
            e.text_input("MS/MS 扫描上限", tr("自动"), disabled=True, key=f"{key}_last_mass")
        if group_selected:
            f.text_input("碰撞能量", " / ".join(f"{step[1]:g}" for step in steps), disabled=True,
                         key=f"{key}_group_energy_{hash(steps)}")
        else:
            energy = f.number_input("碰撞能量", 10., 200., energy, key=f"{energy_key}_energy", disabled=is_ms1)
            if step_selected:
                p["energy_steps"] = steps[:step_index] + ((unit, energy, duration),) + steps[step_index + 1:]
            else:
                p.update(energy_unit=unit, energy=energy, duration=duration)
                if scan == "PRM" and "energy_steps" in p:
                    p["energy_steps"] = ((unit, energy, duration),)

        *isolation_columns, multi = st.columns([1, 1, 1, 1, .9])
        _edit_isolation(st, isolation_columns, item, p, f"{key}_{scan}", disabled=is_ms1 or step_selected)
        if scan == "PRM":
            with multi:
                p = self.edit_energies(st, replace(item, settings=p), f"{key}_energies")
        return p

    def preview(self, item):
        p = item.settings
        return dict(scan=p["scan"], polarity=p["polarity"], duration=p["duration"],
                    energy="" if p["scan"] == "MS1" else f"{p['energy_unit']} {p['energy']:g}",
                    energy_unit=p["energy_unit"],
                    editable_mz=p["scan"] == "PRM")

    def build(self, items, *, tune_file):
        return _write_method(*method_streams(items, tune_file))
