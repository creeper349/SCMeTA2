"""S2IsoMEr 0.5.0 (cefb224) ORA and MSEA for pre-mapped SCMM annotations.

Adapted from https://github.com/alexandrovteam/S2IsoMEr (see S2IsoMEr-LICENSE.md).
SCMM supplies the annotation database, measured background and feature statistics.

SCMM counts each drawn molecule once per ORA table. Common-term ORA counts
features and reports fold enrichment. Signed KS retains all ranked features,
including multiple ions of a molecule, and is positive at the low-statistic
end. GSEA keeps the minimum absolute statistic per sampled molecule as in
Run_bootstrap_MSEA and is positive at the high end. Both ranking methods use
min_size and report the fraction of rounds with a testable set. The permutation
reference is shared across GSEA sets of equal size in identical rankings.
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import entr, softmax


_COLUMNS = [
    "term_id", "hits", "query_size", "term_size", "background_size", "score", "score_sd",
    "score_lower", "score_upper", "p_value", "q_value", "presence", "stability", "passed",
    "hit_features", "mean_ambiguity", "term_support", "valid_rounds", "fallback_rounds",
]


def _probabilities(key, choices, weights):
    supplied = weights.get(key) if weights is not None else None
    if supplied is None:
        return np.full(len(choices), 1. / len(choices))
    w = np.asarray(supplied, dtype=float)
    if w.shape != (len(choices),) or not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0:
        raise ValueError(f"Invalid candidate weights for {key}")
    return w / w.sum()


def calc_ambiguity(candidates, weights=None):
    """Shannon entropy of candidate weights, in bits per annotated feature."""
    return {f: float(entr(_probabilities(f, names, weights)).sum() / np.log(2)) if len(names) > 1 else 0.
            for f, names in candidates.items()}


def _term_support(members, hit_features, candidates, ambiguity):
    """S2IsoMEr Term_ambig_score, averaged over this term's observed hit features."""
    if not hit_features:
        return np.nan, np.nan
    bits = np.array([ambiguity[f] for f in hit_features])
    fractions = np.array([len(members.intersection(candidates[f])) / len(set(candidates[f]))
                          for f in hit_features])
    support = fractions * (1 - softmax(bits)) ** (1 - fractions)
    return bits.mean(), support.mean()


def _draws(features, candidates, lookup, weights, rounds, rng):
    draws = np.empty((rounds, len(features)), dtype=np.int32)
    for i, f in enumerate(features):
        options = [lookup[c] for c in candidates[f]]
        if len(options) == 1:
            draws[:, i] = options[0]
        else:
            draws[:, i] = rng.choice(options, size=rounds, p=_probabilities(f, options, weights))
    return draws


def _unique_mask(values):
    """First occurrence of each molecule within each independent draw."""
    keep = np.zeros_like(values, dtype=bool)
    rows = np.arange(len(values))[:, None]
    _, first = np.unique(values + rows * (int(values.max()) + 1), return_index=True)
    keep.flat[first] = True
    return keep


def _formula_ids(molecules, formulas):
    ids = {}
    codes = []
    have_formula = False
    for name in molecules:
        formula = formulas.get(name)
        known = pd.notna(formula) and str(formula).strip() not in ("", "nan", "None", "<NA>")
        have_formula |= known
        group = ("formula", str(formula).strip()) if known else ("compound", name)
        codes.append(ids.setdefault(group, len(ids)))
    return np.array(codes) if have_formula else None


def _ora_rounds(draws, codes):
    """Return one vectorized Fisher test function bound to the query draws."""
    distinct = _unique_mask(draws)
    n = distinct.sum(axis=1)
    if codes is not None:
        formula_draws = codes[draws]
        n_formulas = _unique_mask(formula_draws).sum(axis=1)
        total_formulas = int(codes.max()) + 1

    def test(member, matches):
        hit = matches & distinct
        tp = hit.sum(axis=1)
        N = np.full(len(n), len(member))
        K = np.full(len(n), member.sum())
        fallback = np.zeros(len(n), dtype=bool)
        if codes is not None:
            # S2IsoMEr adjust_conting_iso: count a missed formula at most once.
            rows, cols = hit.nonzero()
            pairs = rows * total_formulas + formula_draws[rows, cols]
            hit_formulas = np.bincount(np.unique(pairs) // total_formulas, minlength=len(n))
            fn = len(np.unique(codes[member])) - hit_formulas
            tn = (total_formulas - n_formulas) - (n_formulas - hit_formulas)
            # A large query can yield a negative TN; use the unadjusted table in those draws.
            fallback = tn < 0
            K = np.where(fallback, K, tp + fn)
            N = np.where(fallback, N, n + fn + tn)
        p = stats.hypergeom.sf(tp - 1, N, K, n)
        return tp, n, K, N, tp / n * N / K, p, fallback.sum()

    return test


def _signed_ks(matches, exact_cache):
    """Two-sided KS on rank positions. Positive ES denotes the low end of the ranking."""
    total = matches.shape[1]
    k = matches.sum(axis=1)
    product = k * (total - k)
    delta = np.cumsum(matches, axis=1) * total - k[:, None] * np.arange(1, total + 1)
    peak = delta[np.arange(len(k)), np.argmax(np.abs(delta), axis=1)]
    es = peak / product
    p = stats.kstwobign.sf(np.sqrt(product / total) * np.abs(es))
    # signed-ks-test switches from exact to asymptotic when k*(N-k) reaches 10000.
    for i in np.flatnonzero(product < 10000):
        key = (int(k[i]), abs(int(peak[i])))
        if key not in exact_cache:
            x = np.flatnonzero(matches[i])
            y = np.flatnonzero(~matches[i])
            exact_cache[key] = stats.ks_2samp(x, y, method="exact").pvalue
        p[i] = exact_cache[key]
    return es, p


def _running_score(weights, positions, positive):
    """Weighted GSEA running-sum extrema for equally sized sets of ranked positions."""
    k = positions.shape[1]
    w = weights[positions].astype(float, copy=False)
    total = w.sum(axis=1, keepdims=True)
    w[total.ravel() == 0] = 1.
    total[total == 0] = k
    tops = np.cumsum(w, axis=1) / total - (positions - np.arange(k)) / (len(weights) - k)
    upper = tops.max(axis=1)
    if positive:
        return np.maximum(upper, 0.)
    lower = (tops - w / total).min(axis=1)
    return np.where(np.abs(upper + lower) < 1e-14, 0., np.where(upper > -lower, upper, lower))


def _gsea_reference(strata, permutations, seed):
    """Reuse prefixes of random permutations for nested sample sizes, as in fgseaSimple."""
    @lru_cache(maxsize=8)
    def orders(total, start, size):
        rng = np.random.default_rng([seed, total, start])
        indices = np.broadcast_to(np.arange(total, dtype=np.int32), (size, total))
        return rng.permuted(indices, axis=1)

    @lru_cache(maxsize=max(1, 4_000_000 // permutations))
    def null(group, k):
        weights, positive = strata[group]
        result = np.empty(permutations)
        batch = max(1, 500_000 // len(weights))
        for start in range(0, permutations, batch):
            size = min(permutations - start, batch)
            positions = np.sort(orders(len(weights), start, size)[:, :k], axis=1)
            result[start:start+size] = _running_score(weights, positions, positive)
        return np.sort(result)

    return null


def _normalize_gsea(scores, null, positive):
    """fgseaSimple normalizes each sign against the corresponding permutation tail."""
    pos, neg = null[null >= 0], null[null <= 0]
    pos_mean = pos.mean() if len(pos) else 0.
    neg_mean = -neg.mean() if len(neg) else 0.
    scale = np.where((scores > 0) | positive, pos_mean, neg_mean)
    nes = np.divide(scores, scale, out=np.full_like(scores, np.nan), where=scale > 0)
    left = np.searchsorted(null, scores, side="right")
    right = len(null) - np.searchsorted(null, scores, side="left")
    p = np.minimum((left + 1) / (len(neg) + 1), (right + 1) / (len(pos) + 1))
    nes[scores == 0] = 0.
    p[scores == 0] = 1.
    return nes, np.where(np.isfinite(nes), p, np.nan)


def _rank_rounds(draws, ranks, method, bootstrap, min_size, permutations, rng):
    cache = {}
    if method == "gsea" and bootstrap:
        # Run_bootstrap_MSEA resolves repeated molecule names by minimum |statistic|.
        order = np.argsort(np.abs(ranks), kind="stable")
        keep = np.empty_like(draws, dtype=bool)
        keep[:, order] = _unique_mask(draws[:, order])
    else:
        keep = np.ones_like(draws, dtype=bool)
    N = keep.sum(axis=1)
    if method == "gsea":
        _, first, groups = np.unique(np.packbits(keep, axis=1), axis=0, return_index=True, return_inverse=True)
        masks, groups = keep[first], groups.reshape(-1)
        strata = []
        for mask in masks:
            weights = np.abs(ranks[mask])
            if weights.sum():
                scale = 2 ** 30 / weights.sum()
                weights = np.rint(weights * (np.floor(scale) if scale >= 1 else scale))
            strata.append((weights, bootstrap and np.all(ranks[mask] >= 0)))
        null = _gsea_reference(strata, permutations, int(rng.integers(2**32)))

    def test(member, matches):
        matches &= keep
        k = matches.sum(axis=1)
        valid = (k >= min_size) & (k < N)
        score = np.full(len(k), np.nan)
        p = np.full(len(k), np.nan)
        if method == "ks":
            score[valid], p[valid] = _signed_ks(matches[valid], cache)
        else:
            # A common permutation reference is valid across identical rankings and set sizes.
            for group, size in np.unique(np.column_stack((groups[valid], k[valid])), axis=0):
                rows = (groups == group) & (k == size)
                weights, positive = strata[group]
                positions = np.nonzero(matches[rows][:, masks[group]])[1].reshape(-1, size)
                es = _running_score(weights, positions, positive)
                score[rows], p[rows] = _normalize_gsea(es, null(group, size), positive)
        return k, N, k, N, score, p, 0

    return test


def _combine(values):
    """S2IsoMEr metap_sumlog_pvals (Fisher's sum of logs, at least two valid rounds)."""
    values = values[(values > 0) & (values <= 1)]
    if len(values) < 2:
        return np.nan
    return stats.chi2.sf(-2 * np.log(values).sum(), 2 * len(values))


def _summarize(rows, bootstrap, min_hits, alpha, q_cutoff, boot_fraction):
    if not rows:
        return pd.DataFrame(columns=_COLUMNS)
    ps = np.stack([r["p_value"] for r in rows])
    qs = np.full_like(ps, np.nan)
    testable = np.isfinite(ps)
    if bootstrap:
        testable &= testable.mean(axis=1, keepdims=True) > boot_fraction
    if testable.all():
        qs = stats.false_discovery_control(ps, axis=0)
    else:
        for i, mask in enumerate(testable.T):
            if mask.any():
                qs[mask, i] = stats.false_discovery_control(ps[mask, i])
    for row, p, q in zip(rows, ps, qs):
        valid = np.isfinite(p)
        es = row["score"][valid]
        row["valid_rounds"] = int(valid.sum())
        row["presence"] = valid.mean()
        row["stability"] = ((q < q_cutoff) & (p < alpha) & (row["hits"] >= min_hits)).mean()
        row["score_sd"] = es.std(ddof=1) if len(es) > 1 else np.nan
        if bootstrap:
            row["score_lower"], row["score_upper"] = np.quantile(es, [.025, .975])
            row["p_value"], row["q_value"] = _combine(p), _combine(q)
        else:
            row["score_lower"] = row["score_upper"] = np.nan
            row["p_value"], row["q_value"] = p[0], q[0]
        for key in ("hits", "query_size", "term_size", "background_size", "score"):
            row[key] = np.median(row[key][valid]) if bootstrap else row[key][0]
        row["passed"] = (row["hits"] >= min_hits and row["p_value"] < alpha
                         and row["q_value"] < q_cutoff and (not bootstrap or row["presence"] > boot_fraction))
    return pd.DataFrame(rows, columns=_COLUMNS).sort_values(["q_value", "p_value"], ignore_index=True)


def run_enrichment(candidates, terms, *, method="ora", query=None, scores=None, weights=None,
                   formulas=None, n_bootstraps=0, n_permutations=1000, adjust_contingency=True,
                   min_size=3, min_intersection=3, alpha=.05, q_cutoff=.2, boot_fraction=.5,
                   seed=42, progress=None):
    """Analyze a measured background of feature -> candidate IDs against term -> candidate IDs.

    ORA samples the foreground against the fixed union of all background candidates.
    MSEA samples all ranked features. With zero draws, only memberships supported
    by all candidates of a feature count. Bootstrap p_value and q_value are Fisher
    combinations of raw and within-round BH probabilities, respectively.
    """
    if method not in ("ora", "ks", "gsea"):
        raise ValueError(f"Unknown enrichment method: {method}")
    if n_bootstraps == 1 or n_bootstraps < 0:
        raise ValueError("Use zero or at least two bootstrap rounds.")
    if min_size < 1 or (method == "gsea" and n_permutations < 1):
        raise ValueError("Set size and permutation count must be positive.")
    bootstrap = n_bootstraps > 0
    rng = np.random.default_rng(seed)
    candidates = {f: tuple(names) for f, names in candidates.items() if len(names)}
    if method != "ora":
        if scores is None:
            raise ValueError("MSEA requires feature ranking statistics.")
        candidates = {f: names for f, names in candidates.items() if f in scores and not pd.isna(scores[f])}
    features = list(candidates)
    if not features or not terms:
        return pd.DataFrame(columns=_COLUMNS)
    if method == "ora":
        selected = set(() if query is None else query)
        indices = [i for i, f in enumerate(features) if f in selected]
        if not indices:
            return pd.DataFrame(columns=_COLUMNS)
    else:
        ranks = np.array([scores[f] for f in features], dtype=float)
        finite = ranks[np.isfinite(ranks)]
        if len(finite):
            ranks = np.nan_to_num(ranks, neginf=finite.min() - 1, posinf=finite.max() + 1)
        else:
            ranks = np.sign(ranks)
        if np.ptp(ranks) == 0:
            raise ValueError("MSEA needs at least two distinct ranking statistics.")
        indices = np.lexsort((rng.permutation(len(ranks)), ranks if method == "ks" else -ranks))
        ranks = ranks[indices]

    target = [features[i] for i in indices]
    molecules = dict.fromkeys(c for names in candidates.values() for c in names)
    lookup = {name: i for i, name in enumerate(molecules)}
    if bootstrap:
        draws = _draws(target, candidates, lookup, weights, n_bootstraps, rng)
    else:
        draws = np.array(indices)[None, :]
        all_ids = np.array([lookup[c] for names in candidates.values() for c in names])
        offsets = np.cumsum([0] + [len(names) for names in candidates.values()])[:-1]
    if method == "ora":
        codes = _formula_ids(molecules, formulas) if bootstrap and adjust_contingency and formulas else None
        test = _ora_rounds(draws, codes)
    else:
        test = _rank_rounds(draws, ranks, method, bootstrap, min_size, n_permutations, rng)

    ambiguity = calc_ambiguity(candidates, weights)
    rows = []
    for i, (term, members) in enumerate(terms.items()):
        if progress and i % max(1, len(terms) // 50) == 0:
            progress(i / len(terms), f"{method.upper()} · {i + 1}/{len(terms)}")
        members = set(members).intersection(molecules)
        if not members:
            continue
        member = np.zeros(len(lookup), dtype=bool)
        member[[lookup[c] for c in members]] = True
        if not bootstrap:
            member = np.logical_and.reduceat(member[all_ids], offsets)
        if method == "ora" and member.sum() < min_size:
            continue
        matches = member[draws]
        hits, n, K, N, es, p, fallback = test(member, matches)
        if not np.isfinite(p).any():
            continue
        hit_ids = [target[j] for j in np.flatnonzero(matches.any(axis=0))]
        entropy, support = _term_support(members, hit_ids, candidates, ambiguity)
        rows.append(dict(term_id=term, hits=hits, query_size=n, term_size=K, background_size=N,
                         score=es, p_value=p, hit_features=json.dumps(hit_ids, ensure_ascii=False, default=str),
                         mean_ambiguity=entropy, term_support=support, fallback_rounds=fallback))
    result = _summarize(rows, bootstrap, min_intersection if method == "ora" else 0,
                        alpha, q_cutoff, boot_fraction)
    if progress:
        progress(1., f"{method.upper()} · {len(result)}")
    return result
