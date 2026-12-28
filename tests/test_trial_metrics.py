"""Trial metrics computed independently on small, fully specified mass axes."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from scMM.trial_metrics import aggregate_grid, control_signal, evaluate, match_ions, score_curves, sweep, validation_summary
from scMM.util.peak import quantify_cell_features


def ion(mz, role="cell"):
    return {"role": role, "name": f"{role} {mz}", "mz": mz}


def test_control_review_uses_only_valid_frames_and_confirmed_windows():
    eic = np.zeros((12, 3))
    eic[[1, 7], 0] = 9
    eic[:, 1] = 1
    eic[1, 2] = 10
    eic[[2, 4], :] = 999  # unconfirmed pulse and noise guard
    eic[6, :] = np.nan
    eic[3, 0] = 1
    rec = dict(frames=np.arange(100, 124, 2), eic=eic, ranges=[[102, 102], [104, 104], [114, 114]],
               confirmed=[True, False, True], noise_exclusion_mask=np.arange(12) == 4)
    m = pd.DataFrame(dict(status=["matched","absent","matched","matched"], column=[0,-1,1,2]))
    before = eic.copy()
    result = control_signal(rec, m)
    assert result.index.tolist() == [0, 2, 3]
    np.testing.assert_allclose(result.pulse_rate,[1,1,.5])
    np.testing.assert_allclose(result.outside_rate,[1/7,1,0])
    np.testing.assert_allclose(result.pulse_fold,[63,1,np.nan])
    assert result.pulse_enriched.tolist() == [True,False,False]
    np.testing.assert_equal(eic,before)
    rec["noise_exclusion_mask"] = np.ones(12, bool)
    missing = control_signal(rec, m)
    assert missing.outside_rate.isna().all() and not missing.pulse_enriched.any()


@pytest.fixture
def record():
    # Missing SNR marks an unevaluable cell/target pair. Row 3 failed reference confirmation.
    snr = np.array([
        [9, 3,      4, 3, 1, 1,      0, np.nan],
        [8, 1,      5, 4, 4, np.nan, 1, np.nan],
        [5, np.nan, 5, 3, 1, 3,      1, np.nan],
        [7, np.nan, 1, 0, 1, np.nan, 0, np.nan],
    ])
    eic = np.ones((11, 8))
    eic[:, 6] = 0.
    eic[:, 7] = np.nan
    return dict(mz=np.array([100.0004, 120., 140., 160., 180., 200., 220., 240.]),
                mz_range=(90., 250.), ref_mz=np.array([100.]), ppm_tol=5.,
                frames=np.arange(100, 122, 2), rt=np.arange(11) * 60.,
                cell_frames=np.array([102, 108, 114, 118]), confirmed=np.array([True, True, False, True]),
                ranges=np.array([[100, 104], [108, 108], [112, 114], [116, 120]]),
                ref_snr=np.array([[10.], [8.], [1.], [7.]]), eic=eic,
                snr=snr, intensity=np.nan_to_num(snr) * 10,
                score=np.array([.99, .1, .05, .9, .8, .91, 0., np.nan]))


@pytest.fixture
def panel():
    return [ion(100.), ion(120., "background"), ion(140., "background"), ion(160.), ion(180.),
            ion(200.), ion(220.), ion(240.), ion(259.), ion(195.)]


def test_closest_control_and_role_collisions(record):
    ions = [ion(119.9991), ion(120.0001), ion(139.9995), ion(140., "background"),
            ion(100.0004), ion(100.0004, "background")]
    matched = match_ions(record, ions, 10.)
    assert matched.status.tolist() == ["duplicate", "matched", "ambiguous", "ambiguous", "reference", "reference"]
    assert matched.column.tolist() == [1, 1, 2, 2, 0, 0]
    assert matched.ppm.iloc[1] == pytest.approx(-.0001 / 120.0001 * 1e6)
    stats = evaluate(record, list(reversed(ions)), 10., (3., .5, .1))["summary"]
    assert stats["cell_hits"] == stats["cell_total"] == 1
    assert stats["bg_total"] == 0 and np.isnan(stats["bg_rate"])


def test_confirmed_ions_and_per_feature_reasons(record, panel):
    result = evaluate(record, panel, 10., (3., .5, .1))
    row = result["summary"]
    assert (row["candidates"], row["features"], row["windows"], row["cells"]) == (8, 3, 4, 3)
    assert (row["bg_hits"], row["bg_total"], row["bg_rate"]) == (1, 2, .5)
    assert (row["cell_hits"], row["cell_total"], row["cell_rate"]) == (1, 3, 1/3)
    assert (row["median"], row["sparse"], row["empty"]) == (2., 3, 0)
    assert result["cells"]["count"].tolist() == [3, 2, 2, 1]
    assert result["cells"]["min"].tolist() == [1., 4., 7., 9.]
    assert result["ions"].status.tolist() == ["reference"] + ["matched"] * 5 + [
        "no_signal", "no_signal", "outside", "absent"]
    features = result["features"]
    assert features.outcome.tolist() == ["detected", "detected", "score", "detected", "zero",
                                       "unconfirmed", "no_hit", "no_hit"]
    np.testing.assert_array_equal(features.S, record["score"])
    np.testing.assert_array_equal(features.zero_fraction, [0., .5, 1/3, 1/3, 2/3, 1., 1., np.nan])
    assert features.hits.iloc[5] == 1 and features.confirmed_hits.iloc[5] == 0
    assert not features.kept.iloc[5]
    np.testing.assert_array_equal(result["ions"].S.iloc[:8], record["score"])
    assert result["ions"].S.iloc[-2:].isna().all()


def test_reference_diagnostic_uses_extraction_tolerance(record):
    # The reference-to-quantification offset is 4 ppm. Control matching has a separate tolerance.
    cells = evaluate(record, [], 1., (3., .5, .1))["cells"]
    np.testing.assert_array_equal(cells["Quant SNR 100.000400"], record["snr"][:, 0])
    np.testing.assert_array_equal(cells["Ref SNR 100.000000"], record["ref_snr"][:, 0])
    record["ppm_tol"] = 2.
    assert "Quant SNR 100.000400" not in evaluate(record, [], 10., (3., .5, .1))["cells"]


@pytest.mark.parametrize("ions", [[], [ion(195.), ion(260., "background")]])
def test_no_matching_controls_reports_missing_rates(record, ions):
    record["confirmed"][:] = False
    result = evaluate(record, ions, 10., (3., .5, .1))
    stats = result["summary"]
    assert stats["cells"] == 0 and np.isnan(stats["median"])
    assert stats["bg_total"] == stats["cell_total"] == 0
    assert np.isnan(stats["bg_rate"]) and np.isnan(stats["cell_rate"])
    assert sweep({"single": record}, ions, 10., [3.], [.5], [.1])[["bg_rate", "cell_rate"]].isna().all().all()


def test_event_controls_use_original_frame_ids_and_nonoverlapping_matches(record):
    marks = {"trusted": [100, 100, 104, 115], "weak": [104, 108, 112, 113, 999],
             "background": [(100, 108), (106, 114)]}
    stats = evaluate(record, [], 10., (3., .5, .1), marks)["summary"]
    assert (stats["trusted"], stats["trusted_total"]) == (1, 2)
    assert (stats["weak"], stats["weak_total"]) == (1, 3)
    assert (stats["blank_frames"], stats["blank_events"]) == (8, 2)


@pytest.mark.parametrize("snr,max_zero,min_score", [(3., .5, .1), (4., .75, -1.), (10., .995, .1)])
def test_trial_and_formal_thresholds_agree(record, panel, snr, max_zero, min_score):
    record["score"][3] = np.nan
    result = evaluate(record, panel, 10., (snr, max_zero, min_score))
    peaks = dict(intensity=record["intensity"], snr=record["snr"], feature_enrichment=record["score"],
                 baseline=None, feature_noise=None)
    formal = quantify_cell_features(pd.DataFrame(record["eic"], columns=record["mz"]),
                                    {"reference_confirmed": record["confirmed"]}, peaks,
                                    snr, max_zero, feature_enrichment_min=min_score)
    np.testing.assert_array_equal(result["features"].confirmed_hits, formal["n_detected"])
    np.testing.assert_array_equal(result["features"].kept, formal["kept_columns"])
    np.testing.assert_array_equal(result["features"].zero_fraction, formal["zero_fraction"])
    np.testing.assert_array_equal(result["cells"]["count"], (formal["cell_df"] > 0).sum(axis=1))
    if min_score == -1:
        assert result["features"].kept.iloc[3]
    if snr == 10:
        assert result["summary"]["empty"] == result["summary"]["cells"]


def test_sweep_aggregates_eligible_ion_file_pairs(record, panel):
    other = deepcopy(record)
    other["eic"][:, 2] = 0.
    other["snr"][:, 2] = 0.
    other["intensity"][:, 2] = 0.
    other["score"][1] = -.1
    files = {"first": record, "second": other}
    updates = []
    grid = sweep(files, panel, 10., [3., 5.], [.5, .9], [.1, -1.], lambda f, msg: updates.append(f))
    assert len(grid) == 8
    assert updates[-1] == 1. and np.all(np.diff(updates) >= 0)
    first = grid.iloc[0]
    assert first.bg_hits == 1 and first.bg_total == 3 and first.bg_rate == pytest.approx(1/3)
    for row in grid.itertuples():
        settings = (row.snr, row.max_zero, row.min_score)
        parts = [evaluate(r, panel, 10., settings)["summary"] for r in files.values()]
        for key in ("cells", "features", "empty", "sparse", "bg_hits", "bg_total", "cell_hits", "cell_total"):
            assert getattr(row, key) == sum(part[key] for part in parts)
        assert row.cell_rate == pytest.approx(row.cell_hits/row.cell_total)
        assert row.bg_rate == pytest.approx(row.bg_hits/row.bg_total)


def test_evidence_and_coverage_are_measured_before_filtering(record, panel):
    record["polarity"] = "+"
    controls = [dict(ion, evidence="confirmed", polarity="+") for ion in panel]
    controls += [dict(ion(180.), enabled=False), dict(ion(180.), polarity="-")]
    output = evaluate(record, controls, 10., (3., .5, .1), sparse_limit=1)
    values = output["summary"]
    assert output["ions"].status.tolist()[-1] == "polarity"
    assert len(output["ions"]) == len(panel) + 1
    assert (values["matched"], values["eligible"], values["coverage"]) == (5, 8, 5/8)
    assert values["cell_coverage"] == .5 and values["bg_coverage"] == 1
    assert (values["confirmed_total"], values["confirmed_hits"], values["confirmed_rate"]) == (6, 1, 1/6)
    assert (values["discoveries"], values["ctrl_fdp"], values["precision"]) == (2, .5, .5)
    assert (values["Q1"], values["median"], values["Q3"]) == (1.5, 2., 2.5)
    assert values["sparse_rate"] == pytest.approx(1/3)
    assert values["unlabelled"] == 1


def test_sweep_detail_matches_evaluate_with_unsorted_grid_and_missing_windows(record, panel):
    empty = deepcopy(record)
    empty["confirmed"][:] = False
    files = {"first": record, "empty": empty}
    marks = {"first": {"trusted": [102], "weak": [110], "background": [(106, 114)]}}
    grid = sweep(files, panel, 10., [3., 10.], [1., .3, .8], [.1, -1., .09, .8],
                 marks=marks, sparse_limit=2, by_file=True, include_hist=True)
    for row in grid.to_dict("records"):
        settings = (row["snr"], row["max_zero"], row["min_score"])
        ev = evaluate(files[row["file"]], panel, 10., settings, marks.get(row["file"]),
                      sparse_limit=2, include_hist=True)
        for key, value in ev["summary"].items():
            np.testing.assert_equal(row[key], value, err_msg=key)
    first = grid.iloc[0]
    assert (first.trusted_rate, first.weak_rate, first.blank_per_1000) == (1., 0., 200.)
    pooled = aggregate_grid(grid, "pooled")
    np.testing.assert_array_equal(pooled.Q1, grid.loc[grid.file.eq("first"), "Q1"])
    assert pooled.cells.eq(3).all()


def test_macro_and_pooled_quantiles_and_rates_on_upstream_settings(record, panel):
    other = deepcopy(record)
    other["eic"][:, 2] = 0.
    other["score"][1] = -.1
    other["confirmed"][:] = [False, False, False, True]
    files = {"first": record, "second": other}
    detail = pd.DataFrame([
        dict(file=path, setting=setting, threshold=threshold,
             **evaluate(rec, panel, 10., (3., .5, threshold), include_hist=True)["summary"])
        for setting, threshold in enumerate((.1, .9)) for path, rec in files.items()
    ])
    whole = aggregate_grid(detail, "pooled", by=["setting", "threshold"])
    mean = aggregate_grid(detail, "macro")
    assert whole.threshold.tolist() == [.1, .9]
    assert len(whole) == len(mean) == 2
    assert whole.iloc[0].bg_rate == pytest.approx(1/3)
    assert mean.iloc[0].bg_rate == pytest.approx(.25)
    assert whole.iloc[0]["median"] == 1.5 and mean.iloc[0]["median"] == 1.5
    assert whole.iloc[0].Q1 == 1. and mean.iloc[0].Q1 == 1.25
    result = aggregate_grid(detail.drop(columns=["_count_hist", "setting"]), "pooled")
    assert result.Q1.isna().all()
    assert result.iloc[0].features == detail.features.sum()


def test_control_curves_ignore_feature_cutoffs_and_treat_tied_scores_together(record, panel):
    raw = evaluate(record, panel, 10., (10., .1, 1.))["ions"]
    assert raw.outcome.ne("detected").all()
    curves = score_curves(raw)
    assert curves["positives"] == 3 and curves["negatives"] == 2
    assert curves["auc"] == curves["ap"] == 1.
    raw.loc[raw.status == "matched", "S"] = 0.
    ties = score_curves(raw)
    assert ties["auc"] == .5 and ties["ap"] == pytest.approx(.6)
    assert len(ties["roc"]) == 2 and ties["pr"].cutoff.isna().iloc[-1]
    raw.loc[raw.role == "cell", "S"] = np.nan
    missing = score_curves(raw)
    assert np.isnan(missing["auc"]) and missing["pr"].empty and missing["roc"].empty


def test_validation_includes_zero_discoveries_and_groups_replicates():
    rows = pd.DataFrame(dict(file=list("abcdefg"), cell_total=[2] * 7, bg_total=[1] * 6 + [0],
                             bg_hits=[1, 0, 0, 1, 1, 0, 0], cell_hits=[1, 0, 2, 1, 0, 2, 2]))
    summary = validation_summary(rows, {"a": "ab", "b": "ab"})
    assert (summary["groups"], summary["files"], summary["no_discoveries"], summary["excluded"]) == (5, 6, 1, 1)
    assert summary["fdr"] == pytest.approx(2/6)
    assert summary["low"] < summary["fdr"] < summary["high"]
    assert validation_summary(rows, {"a": "ab", "b": "ab"}) == summary
    assert np.isnan(validation_summary(rows.tail(1))["fdr"])
    assert np.isnan(validation_summary(rows.iloc[:3])["low"])


def test_empty_event_matrix_matches_formal_zero_fraction(record, panel):
    for key in ("confirmed", "intensity", "snr", "cell_frames", "ranges", "ref_snr"):
        record[key] = record[key][:0]
    grid = sweep({"one": record, "two": record}, panel, 10., [3.], [1.], [-1.])
    assert grid.features.iloc[0] == 2 * len(record["mz"])
    assert grid.cells.iloc[0] == 0
    assert grid[["median", "Q1", "Q3", "empty_rate", "ctrl_fdp"]].isna().all().all()
    empty = evaluate(record, [], 10., (3., 1., -1.))
    assert score_curves(empty["ions"])["pr"].empty
    np.testing.assert_array_equal(empty["features"].zero_fraction, np.ones(len(record["mz"])))
