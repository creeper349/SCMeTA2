import threading

import pandas as pd

from scMM import ui_runtime


def test_file_label_rows():
    obs = pd.DataFrame({"source_file": pd.Categorical(["3", "1", "1", "3", "2", "1"]),
                        "group": ["a", "b", "c", None, None, "c"]})
    files = ["1", "2", "3"]
    labels = ui_runtime.file_label_rows(obs, files, "group")
    assert [x["label"] for x in labels] == ["", "", "a"]
    assert [x["source_file"] for x in labels] == files
    assert all(not x["label"] for x in ui_runtime.file_label_rows(obs, files, "missing"))


def test_snapshot_rescans_next_render(tmp_path):
    p = tmp_path / "a.raw"
    p.write_bytes(b"1")
    old = ui_runtime.input_snapshot([tmp_path, p])
    p.write_bytes(b"12")
    q = tmp_path / "b.raw"
    q.write_bytes(b"other")
    now = ui_runtime.input_snapshot([tmp_path])
    assert old[0] == [p] and now[0] == [p, q]
    assert old[1][str(p)][0] == 1 and now[1][str(p)][0] == 2


def test_loader_only_once(monkeypatch):
    called = []
    monkeypatch.setattr(ui_runtime, "_started", False)
    monkeypatch.setattr(ui_runtime, "sys", type("Modules", (), {"modules": {}}))
    finished = threading.Event()
    def load():
        called.append(True)
        finished.set()
    monkeypatch.setattr(ui_runtime, "_load_data_layer", load)
    monkeypatch.setenv("SCMETA_GUI_PRELOAD","0")
    ui_runtime.preload_data_layer()
    assert not ui_runtime._started
    monkeypatch.setenv("SCMETA_GUI_PRELOAD","1")
    for _ in range(3):
        ui_runtime.preload_data_layer()
    assert finished.wait(5) and called == [True]


def test_loader_start_failure_keeps_ui_available(monkeypatch):
    monkeypatch.setattr(ui_runtime, "_started", False)
    monkeypatch.setattr(ui_runtime, "sys", type("Modules", (), {"modules": {}}))
    monkeypatch.setenv("SCMETA_GUI_PRELOAD", "1")
    def no_thread(**kwargs):
        raise RuntimeError("not available")
    monkeypatch.setattr(ui_runtime, "Thread", no_thread)
    ui_runtime.preload_data_layer()
    assert not ui_runtime._started

