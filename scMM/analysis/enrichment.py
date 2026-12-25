"""Connect SCMM feature annotations and contrasts to ontology enrichment."""

import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from .group_sets import annotated_names, annotation_isotope_mask


def contrast_scope(data, group_key):
    """Provenance for reusing a test after changing the active layer or filters."""
    return (id(data), id(data.X), data.uns.get("active_layer"),
            np.packbits(data.cell_keep_mask()).tobytes(), np.packbits(data.feature_keep_mask()).tobytes(),
            pd.util.hash_pandas_object(data.obs[group_key]).values.tobytes())


def comparison_counts(data, comparison):
    """Count active cells before per-feature zero and missing-value filtering."""
    if comparison["source"] not in ("contrast", "multigroup"):
        return {}
    groups = (comparison["groups"] if "groups" in comparison
              else [comparison["group_a"], comparison["group_b"]])
    labels = data.obs.loc[data.cell_keep_mask(), comparison["group_key"]].dropna().astype(str)
    return labels.value_counts().reindex(groups, fill_value=0).to_dict()


def _split_names(text, separator):
    if separator == "auto":
        # A slash followed by a fatty-acyl chain is part of the lipid name.
        return re.split(r"\s*(?:\||\n|/(?!\s*(?:[OP]-|[dmt])?\d+:\d+))\s*", text)
    return text.split(separator) if separator else [text]


def _table_records(table, accepted, msms, expand):
    keep = ~table["is_isotope"].astype(bool) & table["match_level"].isin(["MS/MS"] if msms else ["MS1", "MS/MS"])
    if accepted:
        keep &= table["accepted"].astype(bool)
    for row in table.loc[keep].to_dict("records"):
        if row.get("report_level") == "manual":
            yield {**row, "database_id": "", "inchikey": "", "chebi_id": "", "abbreviation": ""}
            continue
        members = row.get("candidate_metrics")
        if expand and isinstance(members, str) and members:
            for member in json.loads(members):
                if not msms or member.get("match_level", row["match_level"]) == "MS/MS":
                    yield {**row, **member, "feature_id": row["feature_id"],
                           "name": member.get("original_name") or member["name"], "report_name": row["name"]}
        else:
            if row.get("isomer_count", 1) > 1:
                row.update(database_id="", inchikey="", chebi_id="")
            yield row


def annotation_records(data, *, source="var", name_key="annotation", id_key=None, formula_key=None,
                       feature_key=None, separator="auto", accepted=True, msms=False, expand=True):
    """One row per feature/candidate. No implicit positional join between obs and var."""
    if source == "table":
        rows = _table_records(data.uns["annotation"]["table"], accepted, msms, expand)
        frame = pd.DataFrame(rows)
    else:
        meta = data.var if source == "var" else data.obs
        frame = pd.DataFrame({"feature_id": meta.index if source == "var" else meta[feature_key].to_numpy(),
                              "name": meta[name_key].to_numpy()})
        for key, column in [(id_key, "database_id"), (formula_key, "formula")]:
            if key:
                frame[column] = meta[key].to_numpy()
        frame = frame.loc[annotated_names(frame["name"])].drop_duplicates()
        records = []
        for row in frame.to_dict("records"):
            names = _split_names(str(row["name"]), separator)
            fields = {}
            for column in ("database_id", "formula"):
                if pd.notna(row.get(column)):
                    values = _split_names(str(row[column]), separator)
                    if len(values) == len(names):
                        fields[column] = values
                    elif column == "formula" and len(values) == 1:
                        fields[column] = values * len(names)
            for i, name in enumerate(names):
                records.append(dict(feature_id=row["feature_id"], name=name, **{c: v[i] for c, v in fields.items()}))
        frame = pd.DataFrame(records)
    keep = data.feature_keep_mask() & ~annotation_isotope_mask(data).to_numpy(dtype=bool)
    if not frame.empty:
        frame["feature_id"] = frame["feature_id"].astype(str)
        frame = frame.loc[frame["feature_id"].isin(data.var_names[keep]) & annotated_names(frame["name"])].copy()
    if frame.empty:
        raise ValueError("没有可用注释，请检查名称列、接受状态和特征 ID。")
    for key in ["name", "database_id", "inchikey", "chebi_id", "formula", "match_level", "report_name", "abbreviation"]:
        frame[key] = frame[key].astype("string").fillna("").str.strip().astype(str) if key in frame else ""
    if "combined_score" not in frame:
        frame["combined_score"] = 0.
    frame["combined_score"] = pd.to_numeric(frame["combined_score"], errors="coerce").fillna(0.).clip(lower=0.)
    return frame


def map_candidates(records, ontology, *, external=False, progress=None):
    """Retain unresolved candidates for the coverage report, including partially mapped features."""
    mapped = []
    cols = ["feature_id", "name", "formula", "database_id", "inchikey", "chebi_id",
            "match_level", "combined_score", "report_name", "abbreviation"]
    for i, row in enumerate(records[cols].to_dict("records")):
        name, fid = row["name"], row["feature_id"]
        dbid = row["database_id"]
        if re.fullmatch(r"lib\d+", dbid):
            dbid = ""
        params = dict(database_id=dbid, chebi_id=row["chebi_id"], inchikey=row["inchikey"], feature_id=fid)
        row["mapped_name"] = name
        if external or ontology.is_lion:
            terms = ontology.match(name, **params)
            for other in (row["report_name"], row["abbreviation"]):
                if ontology.is_lion and not terms and other and other != name:
                    terms = ontology.match(other, **params)
                    if terms:
                        row["mapped_name"] = other
            identity = row["inchikey"] or row["chebi_id"] or dbid
            if not identity and ontology.is_lion and not external:
                ids = ontology.resolve(row["mapped_name"], **params)
                identity = ids[0] if len(ids) == 1 else ""
            identity = identity or name
            if external:
                # Feature-specific assignments can differ even when display names coincide.
                identity = json.dumps([identity, sorted(terms)], ensure_ascii=False)
            matches = [(identity, terms)]
        else:
            matches = [(identifier, ontology.terms_for(identifier)) for identifier in ontology.resolve(name, **params)]
        for candidate, terms in matches or [("", set())]:
            mapped.append({**row, "candidate_id": str(candidate), "term_count": len(terms),
                           "term_ids": json.dumps(sorted(terms), ensure_ascii=False)})
        if progress and (i % 200 == 0 or i == len(records)-1):
            progress((i+1) / len(records), f"Mapping annotations: {i+1}/{len(records)}")
    frame = pd.DataFrame(mapped)
    frame["mapped"] = frame["term_count"] > 0
    frame["complete"] = frame.groupby("feature_id")["mapped"].transform("all")
    frame["candidate_count"] = frame.groupby("feature_id")["candidate_id"].transform("nunique")
    return (frame.sort_values("combined_score", ascending=False, kind="stable")
            .drop_duplicates(["feature_id", "candidate_id", "name", "term_ids"], ignore_index=True))


def differential_input(frame, *, test="mannwhitney", rank="signed_p", cutoff=.05, fold=1., metric="fdr"):
    """Build the tested universe once. Ranking uses all finite scores, without a significance cutoff."""
    selected = frame.set_index("feature_id").copy()
    selected.index = selected.index.astype(str)
    fc = selected["log2_fold_change"]
    selected["direction"] = np.sign(fc)
    tested = np.isfinite(selected["p_value"])
    if rank == "statistic":
        score = selected["statistic"]
        if test == "mannwhitney":
            score = 2 * score / (selected["n_a"] * selected["n_b"]) - 1
    elif rank == "log2fc":
        score = fc
    else:
        score = np.sign(fc) * -np.log10(selected["p_value"].clip(lower=np.finfo(float).tiny))
    selected["rank_score"] = score
    valid = (selected["mean_a"] >= 0) & (selected["mean_b"] >= 0) & fc.notna()
    selected["foreground"] = valid & (selected[metric] <= cutoff) & (fc.abs() >= fold) & fc.ne(0)
    return selected.loc[tested]


def multigroup_input(data, group_key, groups, *, test, include_zeros=True, rank="statistic",
                     cutoff=.05, metric="fdr", progress=None):
    """Test each active feature across the selected groups, with one BH correction."""
    from .statistics import compare_groups

    if test not in ("ANOVA", "Kruskal-Wallis") or len(set(groups)) < 3:
        raise ValueError("多组比较请选择至少三个组别，并使用 ANOVA 或 Kruskal-Wallis。")
    labels = data.obs[group_key].astype("string")
    rows = np.flatnonzero(data.cell_keep_mask() & labels.isin(groups).to_numpy())
    codes = pd.Categorical(labels.iloc[rows], categories=groups).codes
    indices = [np.flatnonzero(codes == i) for i in range(len(groups))]
    if min(map(len, indices)) < 3:
        raise ValueError("参与比较的每个组别至少需要 3 个有效细胞。")
    columns = np.flatnonzero(data.feature_keep_mask())
    records = []
    for start in range(0, len(columns), 256):
        block = columns[start:start + 256]
        matrix = data.X[np.ix_(rows, block)]
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        for column, values in zip(block, matrix.T):
            valid = np.isfinite(values)
            if not include_zeros:
                valid &= values != 0
            samples = [values[idx[valid[idx]]] for idx in indices]
            if min(map(len, samples)) < 3:
                continue
            if test == "ANOVA" and all(np.ptp(x) == 0 for x in samples):
                statistic, p = (0., 1.) if np.ptp(values[valid]) == 0 else (np.inf, 0.)
            else:
                statistic, p = compare_groups(samples, test)
            if np.isfinite(p):
                records.append((data.var_names[column], statistic, p))
        if progress:
            progress((start + len(block)) / len(columns), f"{test} · {start + len(block)}/{len(columns)}")
    if not records:
        raise ValueError("没有可检验的特征。请检查每组的有效细胞数和零值设置。")
    result = pd.DataFrame(records, columns=["feature_id", "statistic", "p_value"]).set_index("feature_id")
    result["fdr"] = stats.false_discovery_control(result.p_value)
    if rank == "statistic":
        scores = result.statistic
        # A perfectly separating ANOVA with zero within-group variance ranks first.
        upper = scores[np.isfinite(scores)].max()
        result["rank_score"] = scores.replace(np.inf, upper + 1 if np.isfinite(upper) else 1.)
    else:
        result["rank_score"] = -np.log10(result.p_value.clip(lower=np.finfo(float).tiny))
    result["foreground"] = result[metric] <= cutoff
    return result


def _membership(mapping, features, *, unique, merge):
    available = mapping.loc[mapping["feature_id"].isin(features) & mapping["complete"]].copy()
    if unique:
        available = available.loc[available["candidate_count"] == 1]
    if available.empty:
        raise ValueError("当前背景没有完整映射的注释，请先检查映射表及候选筛选条件。")
    # Keep one representative for identical unambiguous annotations, independent of the test P values.
    available["ms2"] = available["match_level"].eq("MS/MS")
    available = available.sort_values(["ms2", "combined_score"], ascending=False, kind="stable")
    available = available.drop_duplicates(["feature_id", "candidate_id"])
    if merge:
        single = available.loc[available["candidate_count"] == 1]
        available = available.drop(single.index[single["candidate_id"].duplicated()])
    grouped = available.groupby("feature_id", sort=False)
    candidates = grouped["candidate_id"].agg(list).to_dict()
    weights = grouped["combined_score"].agg(list).to_dict()
    terms, formulas = {}, {}
    for row in available.itertuples():
        if row.formula:
            formulas[row.candidate_id] = row.formula
        for term in json.loads(row.term_ids):
            terms.setdefault(term, set()).add(row.candidate_id)
    return candidates, terms, weights, formulas


def analyze(mapping, names, contrast, *, method="ora", directions="both", mode="common", merge=True,
            weighted=False, draws=0, seed=42, progress=None, **options):
    """Run one ranked contrast or the selected ORA tails against the same measured universe."""
    from .s2isomer import run_enrichment

    ranked = method != "ora"
    if ranked:
        contrast = contrast.loc[np.isfinite(contrast["rank_score"])]
    candidates, terms, weights, formulas = _membership(mapping, contrast.index, unique=mode == "unique", merge=merge)
    universe = contrast.loc[list(candidates)].copy()
    if len(universe) < 2:
        raise ValueError("映射后的背景不足两个特征，请检查注释和本体。")
    if not formulas:
        options["adjust_contingency"] = False
    if weighted:
        weights = {k: v if sum(v) > 0 else [1.] * len(v) for k, v in weights.items()}
    universe["candidate_count"] = [len(candidates[f]) for f in universe.index]
    if ranked:
        if universe["rank_score"].nunique() < 2:
            raise ValueError("排序统计量需要至少两个不同的有效值。")
        queries = {"Ranked": None}
    else:
        selected = universe[universe["foreground"]]
        if directions == "all":
            queries = {"Selected": selected.index.tolist()}
        else:
            queries = {"Upregulated": selected.index[selected.direction > 0].tolist(),
                       "Downregulated": selected.index[selected.direction < 0].tolist()}
            if directions != "both":
                queries = {directions: queries[directions]}
        queries = {name: ids for name, ids in queries.items() if ids}
        if not queries:
            raise ValueError("当前筛选条件下没有已映射的前景特征。")
    targets = candidates if ranked else (f for ids in queries.values() for f in ids)
    if mode == "sample" and not any(len(candidates[f]) > 1 for f in targets):
        mode = "common"
    if mode != "sample":
        options["n_bootstraps"] = 0
    else:
        options.setdefault("n_bootstraps", 100)
    options.setdefault("q_cutoff", .05)
    options.setdefault("min_intersection", 1)
    results = []
    rng = np.random.default_rng(seed)
    for i, (label, query) in enumerate(queries.items()):
        if query and len(query) == len(universe):
            raise ValueError("前景覆盖全部背景，请选择一个子集或改用排序富集。")

        def update(fraction, message):
            if progress:
                progress((i + fraction) / len(queries), f"{label} · {message}")

        result = run_enrichment(candidates, terms, method=method, query=query,
                                scores=universe["rank_score"].to_dict() if ranked else None,
                                weights=weights if weighted else None, formulas=formulas or None,
                                seed=seed, progress=update, **options)
        if result.empty:
            continue
        result.insert(1, "term", result["term_id"].map(names).fillna(result["term_id"]))
        result.insert(2, "group", label)
        if mode == "sample":
            result["ambiguous_features"] = sum(len(candidates[f]) > 1 for f in (query or candidates))
        if not ranked and draws and mode != "sample":
            # Drawing n background units without replacement has this exact marginal distribution.
            result["empirical_p"] = [
                (1 + np.count_nonzero(rng.hypergeometric(size, len(universe) - size, len(query), draws) >= hits))
                / (draws + 1) for size, hits in zip(result["term_size"].astype(int), result["hits"])
            ]
        results.append(result)
    if not results:
        raise ValueError("没有符合要求的类别，请检查映射或降低最小类别大小。")
    table = pd.concat(results, ignore_index=True)
    if mode != "sample":
        table["stability"] = np.nan
    if mode != "sample" and not ranked:
        # Apply one correction across all requested tails, before any display filtering.
        table["q_value"] = stats.false_discovery_control(table.p_value.fillna(1.))
        table["passed"] = ((table.p_value < options.get("alpha", .05)) &
                           (table.q_value <= options["q_cutoff"]) &
                           (table.hits >= options["min_intersection"]))
        if "empirical_p" in table:
            table["empirical_fdr"] = stats.false_discovery_control(table.empirical_p)
    return table.sort_values(["q_value", "p_value"], ignore_index=True), universe.reset_index(names="feature_id")


def member_details(report, row):
    """Retrieve supporting features and only candidates belonging to the selected term."""
    hits = set(json.loads(row["hit_features"]))
    members = report["mapping"]
    members = members.loc[members.feature_id.isin(hits)]
    members = members.loc[members.term_ids.map(lambda text: row["term_id"] in json.loads(text)).astype(bool)]
    return members.drop(columns=["term_ids", "mapped", "complete", "term_count", "candidate_count"]).merge(
        report["background"], on="feature_id", how="left")


def enrichment_report(data, *, ontology_source, ontology_label, annotation, comparison, settings,
                      associations=None, include_roles=False, differential=None,
                      preview=False, progress=lambda *_: None):
    """Build a reproducible snapshot without mutating AnnData during a background job."""
    from .metabolite_ontology import load_ontology

    progress(.02, "Reading ontology")
    ontology = load_ontology(ontology_source, associations, include_roles=include_roles)
    records = annotation_records(data, **annotation)
    mapping = map_candidates(records, ontology, external=associations is not None,
                             progress=lambda f, text: progress(.06 + .24 * f, text))
    settings = dict(settings)
    source = comparison["source"]
    if source == "multigroup":
        settings["directions"] = "all"
    sizes = comparison_counts(data, comparison)
    params = dict(ontology=ontology_label, version=ontology.version, annotation=annotation,
                  include_roles=include_roles, comparison=comparison, settings=settings,
                  layer=data.uns.get("active_layer", "X"), group_sizes=sizes,
                  n_cells=sum(sizes.values()) if sizes else int(data.cell_keep_mask().sum()))
    result = dict(mapping=mapping, parameters=json.dumps(params, ensure_ascii=False))
    if preview or not mapping.complete.any():
        progress(1., "Mapping complete")
        return result

    progress(.32, "Preparing tested features")
    if source == "multigroup":
        contrast = multigroup_input(
            data, comparison["group_key"], comparison["groups"], test=comparison["test"],
            include_zeros=comparison["include_zeros"], **comparison["selection"],
            progress=lambda f, text: progress(.32 + .1*f, text))
    elif source == "manual":
        contrast = pd.DataFrame(index=data.var_names)
        contrast["foreground"] = contrast.index.isin(comparison["features"])
        contrast["direction"] = 0
    elif source == "var":
        column = data.var[comparison["column"]]
        contrast = pd.DataFrame(index=data.var_names)
        if settings["method"] == "ora":
            contrast["foreground"] = column.astype("string").isin(comparison["labels"])
            contrast["direction"] = 0
            contrast = contrast.loc[column.notna()]
        else:
            contrast["rank_score"] = pd.to_numeric(column, errors="coerce").astype(float)
    else:
        if differential is None:
            from scMM.plot.engine import PlotEngine
            differential = PlotEngine.from_adata(data, copy=False).differential_features(
                comparison["group_key"], comparison["group_a"], comparison["group_b"],
                method=comparison["test"], include_zeros=comparison["include_zeros"])
        contrast = differential_input(differential, test=comparison["test"], **comparison["selection"])
    if "mz" in data.var and "mz" not in contrast:
        contrast["mz"] = data.var["mz"].reindex(contrast.index)
    progress(.43, "Testing ontology terms")
    table, background = analyze(mapping, ontology.names, contrast, **settings,
                                progress=lambda f, text: progress(.43 + .56*f, text))
    result.update(results=table, background=background)
    progress(1., "Enrichment complete")
    return result
