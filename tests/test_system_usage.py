from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from scMM import system_usage


class Process:
    def __init__(self, pid, born, seconds, rss, name="python.exe"):
        self.pid, self.born, self.seconds, self.rss = pid, born, seconds, rss
        self._name = name
        self.workers = []

    def name(self):
        return self._name

    def children(self, recursive):
        assert recursive
        return self.workers

    def oneshot(self):
        return nullcontext()

    def create_time(self):
        return self.born

    def cpu_times(self):
        if self.seconds is None:
            raise ProcessLookupError
        return SimpleNamespace(user=self.seconds - .25, system=.25)

    def memory_info(self):
        return SimpleNamespace(rss=self.rss)


@pytest.fixture
def host(monkeypatch):
    server = Process(10, 1, 50, 80)
    counters = SimpleNamespace(user=100, system=50, idle=200, interrupt=3, dpc=4)
    memory = SimpleNamespace(total=1000, available=600)
    clock = SimpleNamespace(now=100)
    monkeypatch.setattr(system_usage, "time", SimpleNamespace(
        time=lambda: clock.now, monotonic=lambda: clock.now))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        Process=lambda: server, Error=ProcessLookupError,
        cpu_times=lambda: counters, virtual_memory=lambda: memory))
    return system_usage.UsageSampler(), server, counters, memory, clock


def test_host_and_application_share_one_cpu_denominator(host):
    sampler, server, cpu, memory, clock = host
    worker = Process(11, 5, 5, 35, "Python3.11")
    browser = Process(12, 6, 8, 200, "msedge.exe")
    server.workers = [worker, browser]
    first = sampler.sample()
    assert first == dict(cpu_used=None, cpu_app=None, memory_total=1000, memory_used=400, memory_app=115)
    cpu.system += 1
    cpu.user += 2
    cpu.idle += 5
    cpu.interrupt += 1
    cpu.dpc += 1
    server.seconds += 1.5
    worker.seconds += .5
    browser.seconds += .5
    memory.available -= 10
    assert sampler.sample() == first
    clock.now += 2
    assert sampler.sample() == dict(cpu_used=37.5, cpu_app=25., memory_total=1000, memory_used=410, memory_app=115)


def test_new_reused_exited_and_inaccessible_workers(host):
    sampler, server, cpu, memory, clock = host
    server.workers = [Process(11, 4, 10, 5), Process(12, 2, 20, 85)]
    sampler.sample()
    server.workers = [
        Process(11, 101, .5, 15, "MSConvert.exe"),  # PID reuse
        Process(13, 101, .5, 25),                   # born within the interval
        Process(14, 3, 25, 30),                     # first seen, already running
        Process(15, 101, None, 100),
    ]
    clock.now += 2
    cpu.user += 2
    cpu.idle += 6
    result = sampler.sample()
    assert result["cpu_app"] == 12.5
    assert result["memory_app"] == 150


def test_bounds_and_empty_intervals(host):
    sampler, server, cpu, memory, clock = host
    sampler.sample()
    clock.now += 1
    assert sampler.sample()["cpu_used"] is None
    memory.available = 950
    server.seconds += .5
    cpu.system += .25
    cpu.idle += .75
    clock.now += 1
    result = sampler.sample()
    assert result["cpu_app"] == result["cpu_used"] == 25
    assert result["memory_app"] == result["memory_used"] == 50


def test_linux_guest_and_iowait_accounting():
    times = SimpleNamespace(user=20, system=10, nice=3, irq=1, softirq=2, steal=1,
                            idle=50, iowait=4, guest=8, guest_nice=1)
    assert system_usage._host_times(times) == (37, 54)


def test_missing_optional_dependency_is_reported_at_construction(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(ImportError, match="psutil"):
        system_usage.UsageSampler()


def test_resource_strip_shares_are_exclusive_and_localized(monkeypatch):
    import re
    from scMM import i18n
    from scMM.ui_layout import usage_html

    sample = dict(cpu_used=40, cpu_app=15, memory_total=8 * 2**30,
                  memory_used=5 * 2**30, memory_app=512 * 2**20)
    html = usage_html(sample)
    assert html.count("SCMeTA") == 2
    assert [float(width) for width in re.findall(r'width:([\d.]+)%', html)] == [
        15, 25, 60, 6.25, 56.25, 37.5]
    assert "已用 40.0%" in html and "已用 62.5%" in html
    assert all(value in html for value in ["512 MiB", "4.5 GiB", "3.0 GiB"])
    monkeypatch.setattr(i18n, "current_language", lambda: "en")
    first = usage_html(dict(sample, cpu_used=None, cpu_app=None))
    assert "Sampling" in first and "Memory" in first and "Free" in first
    assert "None" not in first


def test_resource_refresh_preserves_dialog_and_inputs():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from scMM.ui_layout import resource_strip
from scMM.edit_history import persistent_dialog, resume_dialog
resource_strip(st)
st.session_state["_dialog_rendered"] = False
@persistent_dialog(st, "Test")
def view():
    st.text_input("Label", key="test_label")
if st.button("Open", key="open"):
    view()
st.session_state._refresh_resources()
resume_dialog(st)
""", default_timeout=20).run()
    app.button(key="open").click().run()
    sampler = app.session_state._usage_sampler
    app.text_input(key="test_label").set_value("test").run()
    assert app.session_state._usage_sampler is sampler
    assert app.text_input(key="test_label").value == "test"
    assert len(app.get("html")) == 1
    app.button(key="scmm_dialog_close").click().run()
    assert not app.get("dialog")
    assert not app.exception


def test_busy_resource_strip_reuses_progress_poll(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from scMM import ui_layout

    times = iter([0., .5, 1., 1.5, 2., 2.5])
    monkeypatch.setattr(ui_layout, "monotonic", lambda: next(times))
    app = AppTest.from_string("""
import streamlit as st
from unittest.mock import patch, Mock
from scMM.ui_layout import resource_strip
st.session_state.background_job = True
st.session_state._usage_sampler = Mock()
with patch.object(st, "fragment", side_effect=AssertionError("extra timer")), \\
     patch("scMM.ui_layout.usage_html", return_value="<div>Meter</div>"):
    resource_strip(st)
    for _ in range(5):
        st.session_state._refresh_resources()
    st.session_state.samples = st.session_state._usage_sampler.sample.call_count
""", default_timeout=20).run()
    assert not app.exception
    assert app.session_state.samples == 2
    assert len(app.get("html")) == 1


def test_resource_panel_stops_sampling_while_collapsed():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from scMM.webapp import _task_header
from scMM.i18n import localize
_task_header(localize(st))
""", default_timeout=20).run()
    assert not app.exception and not app.get("html")
    assert "_refresh_resources" not in app.session_state
    app.session_state.scmm_usage_panel = True
    app.run()
    assert len(app.get("html")) == 1
    assert app.button(key="scmm_stop_idle").disabled
    app.session_state.scmm_usage_panel = False
    app.run()
    assert not app.exception and not app.get("html")
    assert "_refresh_resources" not in app.session_state
    assert app.button(key="scmm_stop_idle").disabled
