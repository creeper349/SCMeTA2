"""Metabolite enrichment tab, fed by SCMM's current annotations and contrasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.enrichment import comparison_counts, contrast_scope, enrichment_report, member_details


def _number(st, name, label, default, low, high, step=1):
    from .webapp import _parameter

    value, help_text = _parameter("enrichment." + name, default)
    return st.number_input(label, low, high, value, step, key="enr_" + name, help=help_text)


def _annotations(st, data, sample):
    from .annotation_ui import _path_input

    st.subheader("注释与本体")
    sources = {}
    if "table" in data.uns.get("annotation", {}):
        sources["注释候选表"] = "table"
    if len(data.var.columns):
        sources["var 注释列"] = "var"
    if len(data.obs.columns) >= 2:
        sources["obs 注释映射"] = "obs"
    source = sources[st.selectbox("注释数据来源", list(sources), key="enr_source")]
    config = dict(source=source)
    if source == "table":
        a, b = st.columns(2)
        config.update(accepted=a.checkbox("仅统计已接受注释", True, key="enr_accepted"),
                      msms=b.checkbox("仅 MS/MS 确认", key="enr_msms"))
        config["expand"] = st.checkbox("展开合并前的结构候选", value=sample, key=f"enr_expand_{sample}",
                                       help="使用注释候选表保留的原始结构名。关闭时按报告名称分析。")
    else:
        keys = list(data.var.columns if source == "var" else data.obs.columns)
        a, b = st.columns(2)
        preferred = ["annotation", "manual_annotation", "compound_name", "name", "identification"]
        index = next((keys.index(k) for k in preferred if k in keys), 0)
        config["name_key"] = a.selectbox("物质名称列", keys, index=index, key="enr_name_" + source)
        if source == "obs":
            others = [k for k in keys if k != config["name_key"]]
            config["feature_key"] = b.selectbox("关联 var_names 的特征 ID 列", others,
                                                index=others.index("feature_id") if "feature_id" in others else 0,
                                                key="enr_obs_feature")
        separators = {"自动识别": "auto", "单个名称": "", "|": "|", "/": "/", ";": ";"}
        config["separator"] = b.selectbox("候选名称分隔符", list(separators), key="enr_sep",
                                           help="自动模式保留脂肪链之间的斜杠，例如 PC 16:0/18:1。")
        config["separator"] = separators[config["separator"]]
        a, b = st.columns(2)
        for panel, field, label in [(a, "id_key", "数据库 ID 列"), (b, "formula_key", "分子式列")]:
            value = panel.selectbox(label, ["未指定", *keys], key=f"enr_{source}_{field}")
            config[field] = None if value == "未指定" else value
    path, upload = _path_input(st, "代谢物本体文件（.obo / .obo.gz）", "enr_obo", types=["obo", "gz"])
    source_file = upload if upload is not None else Path(path.strip().strip('"'))
    label = source_file.name
    if upload is not None and path.strip():
        st.caption(f"本次使用上传的文件 {label}。")
    roles = st.checkbox("包括 has_role 生物学角色", key="enr_roles")
    links = None
    if st.checkbox("补充物质与类别映射表", key="enr_use_mapping"):
        links = st.file_uploader("映射表", type=["csv", "tsv", "xlsx", "xls"], key="enr_links",
                                 help="包含 term_id 和 feature_id、compound_id 或 name 中的一列。每行对应一个类别。")
    return config, source_file, label, roles, links


def _obs_comparison(st, panel, data):
    from .webapp import _choice, _parameter

    keys = list(data.obs)
    preferred = ("experimental_group", "group", "condition", "source_file")
    default = next((keys.index(k) for k in preferred if k in keys), 0)
    index, help_text = _choice("enrichment.group_key", keys, default)
    key = panel.selectbox("比较分组（obs）", keys, index=index, key="enr_group_key", help=help_text)
    labels = data.obs.loc[data.cell_keep_mask(), key].dropna().astype(str)
    levels = sorted(labels.unique())
    groups = st.multiselect("比较的组别", levels, default=levels if len(levels) == 2 else [],
                            key=f"enr_groups_{key}", help="两组按选择顺序比较，第一组为 A，第二组为 B。选择三组及以上时进行总体检验。")
    if len(groups) < 2:
        st.info("请至少选择两个有效组别。")
        return dict(source="contrast", group_key=key, groups=groups), None
    multiple = len(groups) > 2
    tests = {"Kruskal-Wallis": "Kruskal-Wallis", "ANOVA": "ANOVA"} if multiple else {
        "Mann–Whitney": "mannwhitney", "Welch t": "welch"}
    index, help_text = _choice("enrichment.multi_test" if multiple else "analysis.diff_test", tests.values())
    a, b = st.columns(2)
    test = tests[a.selectbox("组间检验", list(tests), index=index, key=f"enr_test_{multiple}", help=help_text)]
    use_zeros, zero_help = _parameter("enrichment.include_zeros", True)
    zeros = b.checkbox("组间检验使用零值", use_zeros, key="enr_zeros", help=zero_help)
    if multiple:
        st.caption("每个特征只做一次总体检验，按组间差异强度进行富集分析。")
        return dict(source="multigroup", group_key=key, groups=groups, test=test, include_zeros=zeros), None
    context = dict(group_key=key, group_a=groups[0], group_b=groups[1], test=test, include_zeros=zeros)
    state = st.session_state
    differential = None
    if (state.get("differential_context") == context and state.get("enrichment_scope") == contrast_scope(data, key)
            and not state.differential_result.empty):
        differential = state.differential_result
    return dict(source="contrast", **context), differential


def _comparison(st, data, ranked):
    state = st.session_state
    choices = {"按 obs 分组比较": "contrast"}
    marker = state.get("enrichment_marker")
    if marker and marker["group_key"] in data.obs and marker["scope"] == contrast_scope(data, marker["group_key"]):
        choices["聚类 Marker"] = "marker"
    columns = list(data.var.select_dtypes(include="number") if ranked else data.var)
    if columns:
        choices["var 统计量" if ranked else "var 标签筛选"] = "var"
    if not ranked:
        choices["手动选择特征"] = "manual"
    a, b = st.columns(2)
    source = choices[a.selectbox("排序来源" if ranked else "前景来源", list(choices), key=f"enr_input_{ranked}")]
    comparison, differential = dict(source=source), None
    if source == "var":
        column = b.selectbox("特征字段", columns, key="enr_var_stat")
        comparison["column"] = column
        if not ranked:
            choices = data.var[column].dropna().astype(str).unique()
            comparison["labels"] = st.multiselect("前景标签", choices, key="enr_labels")
    elif source == "manual":
        ids = data.var_names[data.feature_keep_mask()].tolist()
        comparison["features"] = st.multiselect("前景特征", ids, key="enr_manual")
    else:
        if source == "marker":
            groups = marker["frame"].cluster.astype(str)
            cluster = b.selectbox("目标簇", groups.unique(), key="enr_cluster")
            differential = marker["frame"].loc[groups == cluster].drop(columns="cluster")
            comparison.update(group_key=marker["group_key"], group_a=cluster, group_b="rest",
                              test=marker["test"], include_zeros=marker["include_zeros"])
        else:
            comparison, differential = _obs_comparison(st, b, data)
            if "test" not in comparison:
                return comparison, None, "all"
        multiple = comparison["source"] == "multigroup"
        if not multiple:
            st.caption(f"A = {comparison['group_a']} · B = {comparison['group_b']} · log₂ FC = log₂(A/B)")
        if ranked:
            if multiple:
                statistic = "ANOVA F" if comparison["test"] == "ANOVA" else "Kruskal-Wallis H"
                ranks = {statistic: "statistic", "−log10(P)": "neg_log_p"}
            else:
                ranks = {"带方向的 −log10(P)": "signed_p", "log2 FC": "log2fc",
                         "Welch t" if comparison["test"] == "welch" else "秩二列相关系数": "statistic"}
            rank = st.selectbox("排序统计量", list(ranks), key=f"enr_rank_{comparison['test']}")
            comparison["selection"] = dict(rank=ranks[rank])
        else:
            a, b, *extra = st.columns(2 if multiple else 3)
            metric = a.selectbox("差异显著性指标", ["FDR", "P"], key="enr_metric")
            threshold, fold = state.get("enrichment_limits", (.05, 1.)) if not multiple else (.05, None)
            cutoff = b.number_input("差异阈值", 0., 1., float(threshold), .01, key=f"enr_cutoff_{multiple}_{threshold}")
            comparison["selection"] = dict(cutoff=cutoff, metric="fdr" if metric == "FDR" else "p_value")
            if not multiple:
                comparison["selection"]["fold"] = extra[0].number_input(
                    "|log2 FC| 下限", 0., 100., float(fold), .1, key=f"enr_fc_{fold}")
    directions = "all"
    if not ranked and comparison["source"] in ("contrast", "marker"):
        options = {"分别检验上调和下调": "both", "上调": "Upregulated", "下调": "Downregulated", "全部差异特征": "all"}
        directions = options[st.selectbox("富集方向", list(options), key="enr_direction")]
    return comparison, differential, directions


def _settings(st, data):
    st.subheader("富集检验")
    methods = {"显著物质 · 超几何检验": "ora", "排序富集 · Signed KS": "ks", "排序富集 · GSEA": "gsea"}
    modes = {"候选共同类别": "common", "S2IsoMEr 异构体抽样": "sample", "仅唯一注释": "unique"}
    a, b = st.columns(2)
    method = methods[a.selectbox("检验方法", list(methods), key="enr_method")]
    mode = modes[b.selectbox("候选处理", list(modes), key="enr_mode")]
    comparison, diff, directions = _comparison(st, data, method != "ora")
    a, b, c = st.columns(3)
    settings = dict(method=method, mode=mode, directions=directions,
                    min_size=_number(a, "min_size", "最小类别大小", 3, 1, 100000),
                    alpha=_number(b, "alpha", "富集 P 阈值", .05, 0., 1., .01),
                    q_cutoff=_number(c, "q", "合并 q 阈值" if mode == "sample" else "富集 FDR 阈值", .05, 0., 1., .01))
    a, b = st.columns(2)
    if method == "ora":
        settings["min_intersection"] = _number(a, "hits", "最少命中数", 1, 1, 100000)
        if mode != "sample":
            settings["draws"] = _number(b, "draws", "随机背景抽样次数", 1000, 0, 100000, 100)
    elif method == "gsea":
        settings["n_permutations"] = _number(a, "permutations", "GSEA 置换次数", 1000, 10, 100000, 100)
    if mode == "sample":
        a, b = st.columns(2)
        settings["n_bootstraps"] = _number(a, "rounds", "候选抽样次数", 100, 2, 5000, 10)
        settings["boot_fraction"] = _number(b, "presence", "有效轮次比例下限", .5, 0., .99, .05)
    if mode == "sample" or settings.get("draws") or method != "ora":
        settings["seed"] = _number(st, "seed", "随机种子", 42, 0, 2147483647)
    return comparison, diff, settings


def _download(st, label, table, filename):
    st.download_button(label, table.to_csv(index=False).encode("utf-8-sig"), filename,
                       "text/csv", key="enr_download_" + filename, on_click="ignore")


def _charts(st, report, settings):
    from .plot.enrichment import enrichment_figure, render_enrichment
    from .webapp import _plotly_with_export

    table = report["results"]
    sampled = table.stability.notna().any()
    method = settings["method"]
    a, b, c, d = st.columns(4)
    kind = a.radio("富集图", ["气泡图", "柱状图"], horizontal=True, key="enr_plot_type")
    bubble = kind == "气泡图"
    scores = {"ora": "Fold enrichment", "ks": "Signed KS", "gsea": "NES"}
    metrics = {"Combined q" if sampled else "BH FDR": "fdr", scores[method]: "enrichment", "命中数": "hits"}
    if sampled:
        metrics["显著轮次比例"] = "stability"
    sort = metrics[b.selectbox("排序依据", list(metrics), key="enr_sort")]
    top = c.number_input("显示类别数", 1, 200, 10, key="enr_top")
    cmaps = ["viridis", "plasma", "magma", "cividis", "RdBu_r", "Spectral_r", "tab20"]
    cmap = d.selectbox("cmap", cmaps, index=0 if bubble else 4, key=f"enr_cmap_{bubble}")
    a, b, c, d = st.columns(4)
    channels = [k for k, v in metrics.items() if not bubble or v in ("fdr", "stability")]
    default_channel = channels.index("显著轮次比例") if sampled and bubble else 0
    channel = metrics[a.selectbox("气泡颜色" if bubble else "柱长", channels, index=default_channel,
                                  key=f"enr_channel_{sampled}_{bubble}")]
    wrap = b.number_input("标签换行宽度", 10, 100, 32, key="enr_wrap")
    if c.checkbox("只绘制通过阈值的类别", key="enr_filter"):
        table = table[table.passed]
    interval = sampled and bubble and d.checkbox("抽样分位区间", True, key="enr_interval")
    if table.empty:
        st.info("当前阈值下没有可绘制的类别。")
        return
    try:
        fig = enrichment_figure(table, "bubble" if bubble else "bar", ranked=method != "ora",
                                sort_by=sort, top=top, cmap=cmap, threshold=settings["q_cutoff"],
                                color_by=channel if bubble else "fdr", bar_by="fdr" if bubble else channel,
                                wrap=wrap, show_intervals=interval, score_label=scores[method])
    except ValueError as exc:
        st.info(str(exc))
        return
    key = "enrichment_bubble" if bubble else "enrichment_bar"
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                            key=f"{key}_{st.session_state.get('enrichment_revision', 0)}")
    _plotly_with_export(st, fig, key, redraw=render_enrichment, render=False)
    points = event.get("selection", {}).get("points", [])
    if points:
        point = points[-1]
        trace = fig.data[point.get("curve_number", 0)]
        index = point.get("point_index", point.get("point_number"))
        if index is not None and trace.customdata is not None and 0 <= index < len(trace.customdata):
            term, group = trace.customdata[index][:2]
            return str(term), str(group)


def _mapping_view(st, mapping):
    status = st.radio("映射状态", ["全部", "仅完整映射", "待补充映射"], horizontal=True, key="enr_map_view")
    if status != "全部":
        mapping = mapping.loc[mapping.complete == (status == "仅完整映射")]
    st.dataframe(mapping, hide_index=True, width="stretch", height=280)
    _download(st, "导出映射明细", mapping, "enrichment_mapping.csv")


def _report(st, data, report):
    params = json.loads(report["parameters"])
    settings, comparison = params["settings"], params["comparison"]
    mapping = report["mapping"]
    st.subheader("本体映射与富集结果")
    if "group_key" in comparison:
        if params.get("group_sizes"):
            sep = " vs " if "group_a" in comparison else ", "
            groups = sep.join(f"{label} (n={n})" for label, n in params["group_sizes"].items())
        elif "group_a" in comparison:
            groups = f"{comparison['group_a']} vs {comparison['group_b']}"
        else:
            groups = ", ".join(comparison["groups"])
        comparison_text = " · ".join(filter(None, [comparison["group_key"], groups, comparison.get("test")]))
    else:
        comparison_text = comparison.get("column", "Manual")
    st.caption(" · ".join([params["ontology"], str(params["version"]), str(params["layer"]),
                           comparison_text, settings["method"].upper()]))
    counts = mapping.groupby("feature_id").mapped.agg(["any", "all"])
    a, b, c, d = st.columns(4)
    a.metric("已注释特征", len(counts))
    b.metric("完整映射", int(counts["all"].sum()))
    c.metric("部分映射", int((counts["any"] & ~counts["all"]).sum()))
    d.metric("未映射", int((~counts["any"]).sum()))
    if "results" not in report:
        st.info("统计使用完整映射的特征。可在映射表中核对缺失条目。")
        _mapping_view(st, mapping)
        return
    results = report["results"]
    sample = results.stability.notna().any()
    background = report["background"]
    st.caption(f"统计背景 {len(background)} 个特征，多个候选 {int((background.candidate_count > 1).sum())} 个。")
    if sample:
        st.caption("Combined q 为各轮 BH 校正值的 Fisher 合并结果。重复抽样共享原始数据，建议结合显著轮次比例解读。")
        if results.ambiguous_features.eq(0).any():
            st.info("部分方向的前景仅含唯一候选，重复抽样会放大合并显著性，请同时参考单次检验。")
        if results.fallback_rounds.sum():
            st.warning("部分轮次按分子式校正后计数为负，已使用原始列联表，次数见 fallback_rounds。")
    elif settings["mode"] == "sample":
        st.info("待抽样的特征均为唯一候选，已直接进行单次检验。")
    if settings["method"] == "ks":
        st.caption("Signed KS 为正时富集在统计量低值端，为负时富集在高值端。")
    elif settings["method"] == "gsea":
        st.caption("NES 为正时富集在统计量高值端，为负时富集在低值端。")
    charts, values, links = st.tabs(["富集图", "检验结果与背景", "映射明细"])
    with charts:
        focus = _charts(st, report, settings)
    with links:
        _mapping_view(st, mapping)
    with values:
        display = results.rename(columns={"q_value": "combined_q" if sample else "BH_FDR",
                                          "p_value": "combined_p" if sample else "p_value"})
        if not sample:
            display = display.drop(columns=["presence", "stability", "valid_rounds", "fallback_rounds",
                                            "score_sd", "score_lower", "score_upper"])
        st.dataframe(display.drop(columns="hit_features"), hide_index=True, width="stretch", height=300)
        a, b, c = st.columns(3)
        _download(a, "导出富集结果", display, "metabolite_enrichment.csv")
        _download(b, "导出统计背景", background, "enrichment_background.csv")
        if c.button("写入当前数据", key="enr_write", help="写入 uns['metabolite_enrichment']，保存 H5AD 后可再次查看。"):
            data.uns["metabolite_enrichment"] = report
            st.session_state.pop("h5ad_download", None)
            st.success("富集结果已写入当前数据。")
    st.subheader("命中物质")
    pairs = list(zip(results.term_id, results.group))
    if focus in pairs and st.session_state.get("enr_point") != focus:
        st.session_state.enr_term = pairs.index(focus)
    st.session_state.enr_point = focus
    i = st.selectbox("点选图中类别或从列表选择", range(len(results)), key="enr_term",
                     format_func=lambda i: f"{results.term.iloc[i]} · {pairs[i][0]} · {pairs[i][1]}")
    row = results.iloc[i]
    details = member_details(report, row)
    q_name = "Combined q" if sample else "BH FDR"
    st.caption(f"{row.term_id} · {row.group} · {row.hits:g} / {row.term_size:g} · {q_name} = {row.q_value:.3g}")
    if sample:
        st.caption("列出抽样中曾命中的特征及其对应候选。图中的命中数为各轮中位数。")
    st.dataframe(details, width="stretch", hide_index=True, height=230)
    _download(st, "导出命中物质", details, "enrichment_hits.csv")


def render_enrichment(st, data, terminal):
    from .webapp import _execute
    from .analysis.annotation_tools import read_annotation_table

    state = st.session_state
    if not (len(data.var.columns) or "table" in data.uns.get("annotation", {}) or len(data.obs.columns) >= 2):
        st.info("请先在物质注释页面写入注释名称或接受候选。")
        return
    left, right = st.container(key="enrichment_settings").columns(2, gap="medium")
    with right:
        comparison, diff, settings = _settings(st, data)
    with left:
        sampled = settings["mode"] == "sample"
        annotation, source, label, roles, links = _annotations(st, data, sampled)
        settings["merge"] = st.checkbox("合并重复的唯一物质", True, key="enr_merge",
                                        help="按 MS/MS 证据和注释分数选择代表峰。")
        if sampled:
            if annotation["source"] == "table":
                settings["weighted"] = st.checkbox("按候选综合分数加权抽样", key="enr_weights")
            if settings["method"] == "ora":
                settings["adjust_contingency"] = st.checkbox("按分子式校正列联表",
                    value=annotation["source"] == "table" or bool(annotation.get("formula_key")),
                    key="enr_formula", help="按 S2IsoMEr 处理未命中的同分子式候选，缺少分子式时按独立物质计算。")
            st.caption("每轮按特征抽取一个候选。超几何检验抽取前景候选，排序检验抽取全部候选。")
    first, second = st.columns(2)
    preview = first.button("预览本体映射", key="enr_preview", width="stretch")
    pending = comparison["source"] == "contrast" and "group_a" not in comparison
    run = second.button("运行富集分析", type="primary", key="enr_run", width="stretch", disabled=pending)
    if preview or run:
        def compute(progress):
            mapping = read_annotation_table(links) if links else None
            return enrichment_report(data, ontology_source=source, ontology_label=label,
                                     annotation=annotation, comparison=comparison, settings=settings,
                                     associations=mapping, include_roles=roles, differential=diff,
                                     preview=preview, progress=progress)

        def finish(report):
            state.enrichment_snapshot = (id(data), report)
            state.enrichment_revision = state.get("enrichment_revision", 0) + 1
            state.pop("enr_term", None)
            state.pop("enr_point", None)

        if isinstance(source, Path) and not source.is_file():
            st.warning("请选择或上传本体文件。")
        elif state.enr_use_mapping and links is None:
            st.warning("请上传物质与类别映射表。")
        else:
            _execute(st, terminal, "预览本体映射" if preview else "代谢物富集分析", compute,
                     "analysis", on_success=finish)
    dataset, snapshot = state.get("enrichment_snapshot", (None, None))
    report = snapshot if dataset == id(data) else data.uns.get("metabolite_enrichment")
    if report:
        saved = json.loads(report["parameters"])
        if saved.get("group_sizes"):
            cells_changed = saved["group_sizes"] != comparison_counts(data, comparison)
        else:
            cells_changed = saved["n_cells"] != int(data.cell_keep_mask().sum())
        if (saved["annotation"] != annotation or saved["comparison"] != comparison or saved["settings"] != settings
                or saved["include_roles"] != roles or saved["ontology"] != label
                or saved["layer"] != data.uns.get("active_layer", "X") or cells_changed):
            st.info("下方显示上次计算结果。请重新运行以应用当前设置。")
        _report(st, data, report)
