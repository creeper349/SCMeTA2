"""Compact layout shared by the workbench pages."""

from html import escape
from pathlib import Path
from time import monotonic

IDLE_INTERVAL = 5
TASK_INTERVAL = 2


def section(st, title):
    """A permanent heading and its controls in the same container."""
    panel = st.container()
    panel.subheader(title, anchor=False)
    return panel


def apply_styles(st):
    st.html(Path(__file__).with_name("workbench.css"))


def figure_preview(panel):
    preview = panel.container(key="scmm_figure_preview")
    title, render, save = preview.columns([1.5, 1, 1], vertical_alignment="center")
    title.markdown("#### 图片预览")
    return preview, render, save


def _memory(value):
    return f"{value / 2**30:.1f} GiB" if value >= 2**30 else f"{value / 2**20:.0f} MiB"


def usage_html(sample):
    from .i18n import tr

    def label(text):
        return escape(tr(text))

    def meter(name, total, used, app, fmt):
        if used is None:
            return (f'<div class="scmm-meter"><div class="scmm-meter-line"><b>{name}</b>'
                    f'<div class="scmm-track"></div>—</div>{label("正在采样…")}</div>')
        portions = (("app", "SCMeTA", app), ("other", label("其他占用"), used - app),
                    ("free", label("空闲"), total - used))
        bars = "".join(f'<span class="scmm-{key}" style="width:{100 * n / total:.4f}%"></span>'
                       for key, _, n in portions)
        legend = "".join(f'<span><i class="scmm-{key}"></i>{text} <b>{fmt(n)}</b></span>'
                         for key, text, n in portions)
        summary = f'{label("已用")} {100 * used / total:.1f}%'
        return f"""
        <div class="scmm-meter" title="{name} · {label("已用")} {fmt(used)} / {fmt(total)}">
          <div class="scmm-meter-line"><b>{name}</b>
            <div class="scmm-track" aria-hidden="true">{bars}</div><b>{summary}</b>
          </div>
          <div class="scmm-meter-key">{legend}</div>
        </div>"""

    cpu = meter("CPU", 100, sample["cpu_used"], sample["cpu_app"], lambda x: f"{x:.1f}%")
    memory = meter(label("内存"), sample["memory_total"], sample["memory_used"], sample["memory_app"], _memory)
    return f'<div class="scmm-meters" role="group" aria-label="{label("系统资源")}">{cpu}{memory}</div>'


def resource_strip(st):
    from .system_usage import UsageSampler

    if "_usage_sampler" not in st.session_state:
        try:
            st.session_state._usage_sampler = UsageSampler()
        except ImportError:
            st.caption("安装 psutil 后可查看系统资源占用。")
            return

    sampler = st.session_state._usage_sampler
    busy = st.session_state.get("background_job") is not None

    def refresh():
        slot = st.empty()
        next_update = 0.
        html = None

        def draw():
            nonlocal next_update, html
            now = monotonic()
            if now < next_update and not busy:
                return
            try:
                if now >= next_update:
                    html = usage_html(sampler.sample())
                    next_update = now + TASK_INTERVAL
                slot.html(html)
            except OSError:
                slot.caption("暂时无法读取系统资源。")

        st.session_state._refresh_resources = draw
        # A running job's fragment claims this slot on its first progress poll.
        if not busy:
            draw()

    with st.container(key="scmm_usage"):
        # Reuse the job's progress poll instead of starting another Streamlit timer.
        if busy:
            refresh()
        else:
            st.fragment(run_every=IDLE_INTERVAL)(refresh)()
