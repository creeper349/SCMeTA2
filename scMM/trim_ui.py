"""Per-file frame selection for the data import workflow."""
from pathlib import Path

from scMM.ui_layout import section


def input_snapshot(paths):
    """Share one directory listing and per-file metadata within this render."""
    from scMM.file.acquisition import resolve_ms_files

    files = resolve_ms_files(paths)
    signatures = {}
    for path in files:
        info = path.stat()
        signatures[str(path)] = (info.st_size, info.st_mtime_ns)
    return files, signatures


def render_trim_tool(st, paths, terminal, *, snapshot=None):
    from scMM.file.trim import frame_extent
    from scMM.webapp import _execute, _parameter

    files, signatures = input_snapshot(paths) if snapshot is None else snapshot
    saved = st.session_state.setdefault("file_crop_settings", {})
    extents = st.session_state.setdefault("file_crop_extents", {})
    with section(st, "文件裁剪（逐文件时间 / 帧序号）"):
        if not files:
            st.info("选择 mzML、mzXML 或 RAW 文件后可配置裁剪。")
            return {}
        st.caption("先选择输入文件，再加载滑块。拖动两个端点选择保留区间，各文件独立设置，随“开始峰提取”生效。")
        if st.button("加载各文件裁剪滑块", key="trim_load"):
            def read(progress):
                result = dict(extents)
                for index, path in enumerate(files):
                    key = str(path)
                    if result.get(key, {}).get("signature") != signatures[key]:
                        result[key] = dict(frame_extent(path), signature=signatures[key])
                    progress((index + 1) / len(files), f"读取时间与帧范围: {index + 1}/{len(files)} files")
                return result
            result = _execute(st, terminal, "读取裁剪范围", read,
                              on_success=lambda result: st.session_state.update(file_crop_extents=result))
            if result is not None:
                extents = result
        ready = [path for path in files if extents.get(str(path), {}).get("signature") == signatures[str(path)]]
        if not ready:
            return {}
        panels = st.container(height=380 if len(ready) > 2 else "content")
        selected = {}
        for path in ready:
            key = str(path)
            extent = extents[key]
            settings = saved.setdefault(key, {})
            if settings.get("signature") != signatures[key]:
                settings.clear()
                settings["signature"] = signatures[key]
            token = f"trim_{key}_{signatures[key]}"
            panels.markdown(f"**{path.name}**")
            panels.caption(f"{extent['frames']} 帧，{extent['rt_min'] / 60:.3f}–{extent['rt_max'] / 60:.3f} 分钟")
            options = ["全部帧", "按时间", "按帧序号", "时间与帧序号"]
            mode_key = token + "_mode"
            if mode_key not in st.session_state:
                st.session_state[mode_key] = settings.get("mode", "全部帧")
            mode = panels.radio("裁剪方式", options, key=mode_key, horizontal=True)
            bounds = {}
            if mode in {"按时间", "时间与帧序号"}:
                lower, upper = extent["rt_min"] / 60, extent["rt_max"] / 60
                slider_key = token + "_rt"
                if lower < upper:
                    if slider_key not in st.session_state:
                        st.session_state[slider_key] = tuple(settings.get("rt_minutes", (lower, upper)))
                    window = panels.slider("保留时间区间（分钟）", lower, upper,
                                       step=max((upper - lower) / 10000, .000001),
                                       format="%.4f", key=slider_key,
                                       help=_parameter("trim.rt_range", None)[1])
                else:
                    window = (lower, upper)
                    panels.caption(f"时间范围为 {lower:.4f} 分钟。")
                settings["rt_minutes"] = list(window)
                bounds["rt_range"] = [window[0] * 60, window[1] * 60]
            if mode in {"按帧序号", "时间与帧序号"}:
                last = extent["frames"] - 1
                slider_key = token + "_frames"
                if last > 0:
                    if slider_key not in st.session_state:
                        st.session_state[slider_key] = tuple(settings.get("frames", (0, last)))
                    window = panels.slider("保留原始帧区间（从 0 开始）", 0, last, step=1, key=slider_key,
                                       help=_parameter("trim.frame_range", None)[1])
                else:
                    window = (0, 0)
                    panels.caption("文件仅包含第 0 帧。")
                settings["frames"] = list(window)
                bounds["frame_range"] = list(window)
            settings["mode"] = mode
            if bounds:
                selected[key] = bounds
            if path != ready[-1]:
                panels.divider()
        st.caption("区间包含两个端点；时间与帧序号同时启用时取交集。帧序号对应原始文件。")
    return selected
