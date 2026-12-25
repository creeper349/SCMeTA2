import json
from itertools import combinations
from string import ascii_lowercase

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scMM.analysis import s2isomer as s2


def test_bootstrap_against_s2isomer_r_0_5_0(monkeypatch):
    # R 4.4.3, S2IsoMEr cefb224: adjust_conting_iso + ora_conting_decoupleR,
    # fisher.test(alternative="greater"), p.adjust("BH"), metap_sumlog_pvals.
    db = {"f1": ["a", "b"], "f2": ["c", "d"], **{m: [m] for m in ascii_lowercase[4:16]}}
    formulas = {m: "F" if m in "ab" else "F" + m for m in ascii_lowercase[:16]}
    terms = {"alpha": list("acegik"), "beta": list("abflmno"), "gamma": list("dep"), "zero": list("hi")}
    samples = np.array([[0, 2, 4], [1, 2, 4], [0, 3, 4], [1, 3, 4]])
    monkeypatch.setattr(s2, "_draws", lambda *args: samples)
    table = s2.run_enrichment(db, terms, query=["f1", "f2", "e"], formulas=formulas,
                             n_bootstraps=4, min_size=1, min_intersection=1, alpha=.1, q_cutoff=.7)
    table = table.set_index("term_id").loc[list(terms)]
    np.testing.assert_allclose(table.p_value, [.09077984181168716, .9611036450247801, .1233307002257054, 1])
    np.testing.assert_allclose(table.q_value, [.6274527942083679, .9999951726210822, .7995191251056395, 1])
    np.testing.assert_allclose(table.score, [2, 1, 2.5, 0])
    np.testing.assert_allclose(table.score_sd, [.8164965809277260, 0, .9622504486493764, 0])
    assert table.passed.tolist() == [True, False, False, False]
    assert table.loc["alpha", "mean_ambiguity"] == pytest.approx(2 / 3)
    assert table.loc["beta", "term_support"] == 1
    assert table.fallback_rounds.sum() == 0


def test_common_terms_and_measured_background():
    db = {"x": ["a", "b"], "y": ["b"], "z": ["c"], "w": ["d"], "unknown": []}
    terms = {"shared": ["a", "b", "other"], "specific": ["b"], "absent": ["c"]}
    table = s2.run_enrichment(db, terms, query=["x", "x", "y", "unknown"], min_size=1,
                              min_intersection=1).set_index("term_id")
    assert table.loc["shared", "hits"] == 2 and table.loc["specific", "hits"] == 1
    assert table.loc["shared", "score"] == 2
    assert table.loc["shared", "p_value"] == pytest.approx(stats.fisher_exact([[2, 0], [0, 2]], "greater").pvalue)
    assert table.loc["shared", "q_value"] == pytest.approx(.5)
    assert table.loc["absent", "p_value"] == 1
    assert table.background_size.eq(4).all()
    assert json.loads(table.loc["specific", "hit_features"]) == ["y"]
    assert s2.run_enrichment(db, terms, query=[]).empty


def test_weighted_candidates_and_same_molecule_counted_once():
    db = {"x": ["a", "b"], "y": ["b"], "z": ["c"], "w": ["d"]}
    weights = {"x": [0., 1.]}
    args = dict(query=["x", "y"], n_bootstraps=12, weights=weights, min_size=1)
    result = s2.run_enrichment(db, {"B": ["b"]}, **args).iloc[0]
    assert result.hits == result.query_size == 1
    assert result.term_size == 1 and result.background_size == 4
    assert result.score == result.score_lower == result.score_upper == 4
    assert set(json.loads(result.hit_features)) == {"x", "y"}
    assert s2.calc_ambiguity(db, weights)["x"] == 0
    assert s2.calc_ambiguity(db)["x"] == 1
    assert s2.calc_ambiguity(db, {"x": [1., 3.]})["x"] == pytest.approx(.8112781245)
    with pytest.raises(ValueError, match="weights"):
        s2.calc_ambiguity(db, {"x": [0., 0.]})


def test_large_foreground_falls_back_to_nonnegative_fisher_table():
    db = {c: [c] for c in "abcd"}
    args = dict(query=list("abc"), n_bootstraps=3, formulas=dict(zip(db, db)), min_size=1)
    row = s2.run_enrichment(db, {"D": ["d"]}, **args).iloc[0]
    assert row.fallback_rounds == 3 and row.background_size == 4
    assert row.p_value == 1.
    plain = s2.run_enrichment(db, {"D": ["d"]}, adjust_contingency=False, **args).iloc[0]
    assert plain.fallback_rounds == 0
    assert plain.score == row.score


def test_signed_ks_direction_exact_and_bootstrap_presence():
    scores = {str(i): i for i in range(1, 10)}
    db = {f: [f] for f in scores}
    terms = {"low": ["1", "2", "4"], "high": ["6", "8", "9"]}
    table = s2.run_enrichment(db, terms, method="ks", scores=scores).set_index("term_id")
    np.testing.assert_allclose(table.loc[["low", "high"], "score"], [5/6, -5/6])
    np.testing.assert_allclose(table.p_value, .09523809523809523)  # R ks.test(exact=TRUE)
    db["1"] = ["1", "other"]
    options = dict(method="ks", scores=scores, n_bootstraps=80, seed=103, boot_fraction=.9)
    a = s2.run_enrichment(db, terms, **options)
    b = s2.run_enrichment(db, terms, **options)
    pd.testing.assert_frame_equal(a, b)
    low = a.set_index("term_id").loc["low"]
    assert .1 < low.presence < .9 and low.valid_rounds == 80 * low.presence
    assert not low.passed and np.isnan(low.q_value)


def test_gsea_weighted_ecdf_and_exact_null_tails():
    weights = np.array([4., 3., 1., 0., 1., 3.])
    positions = np.array(list(combinations(range(6), 2)))
    score = s2._running_score(weights, positions, False)
    # R fgsea calcGseaStat on all combn(6, 2) subsets, scoreType = "std" / "pos".
    prefix = [1, .8, 1, .8, 4/7, .75, .75, .5]
    np.testing.assert_allclose(score, prefix + [-.5, 0, -.5, -.75, -.75, -1, -1])
    np.testing.assert_allclose(s2._running_score(weights, positions, True),
                               prefix + [.25, .5, .25, 0, .25, 0, 0])
    null = np.sort(score)
    nes, p = s2._normalize_gsea(np.array([1., -1.]), null, False)
    assert nes[0] == pytest.approx(1 / null[null >= 0].mean())
    assert nes[1] == pytest.approx(1 / null[null <= 0].mean())
    assert p[0] == pytest.approx((1 + (null >= 1).sum()) / (1 + (null >= 0).sum()))
    assert p[1] == pytest.approx((1 + (null <= -1).sum()) / (1 + (null <= 0).sum()))


@pytest.mark.parametrize("rounds", [0, 20])
def test_gsea_signed_reproducibility_and_rounds(rounds):
    db = {str(i): [str(i)] for i in range(16)}
    db["1"] = ["1", "0"]
    terms = {"low": ["0", "1", "2", "3"], "high": ["12", "13", "14", "15"]}
    scores = {str(i): i - 7 for i in range(16)}
    options = dict(method="gsea", scores=scores, n_bootstraps=rounds, n_permutations=200, seed=17)
    a = s2.run_enrichment(db, terms, **options)
    pd.testing.assert_frame_equal(a, s2.run_enrichment(db, terms, **options))
    a = a.set_index("term_id")
    assert a.loc["low", "score"] < 0 < a.loc["high", "score"]
    assert a.valid_rounds.eq(rounds or 1).all()
    assert a.p_value.between(0, 1).all()


def test_gsea_nonnegative_ranking_zero_and_high_end():
    db = {i: [i] for i in range(30)}
    terms = {"bottom": range(7), "top": range(23, 30)}
    result = s2.run_enrichment(db, terms, method="gsea", scores={i: i / 3 for i in db},
                               n_bootstraps=10, n_permutations=200).set_index("term_id")
    assert result.loc["bottom", "score"] == 0
    assert result.loc["bottom", "q_value"] == result.loc["bottom", "p_value"] == 1
    assert result.loc["bottom", "valid_rounds"] == 10
    assert result.loc["top", "score"] > 0
    nes, p = s2._normalize_gsea(np.array([0.]), np.zeros(20), positive=True)
    assert nes[0] == 0 and p[0] == 1


def test_rank_limits_and_missing_formulas():
    db = {i: [i] for i in range(8)}
    terms = {"low": range(3), "universe": range(8)}
    with pytest.raises(ValueError, match="distinct"):
        s2.run_enrichment(db, terms, method="ks", scores={i: 1 for i in db})
    row = s2.run_enrichment(db, terms, method="ks", scores={i: i for i in db})
    assert row.term_id.tolist() == ["low"]
    row = s2.run_enrichment(db, terms, query=[0, 1], n_bootstraps=2,
                            formulas={0: "", 1: None, 2: np.nan})
    assert row.background_size.eq(8).all()
