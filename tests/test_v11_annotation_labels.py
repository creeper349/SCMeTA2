"""Preserve saved evidence levels and reject nonunique mass associations."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad

from scMM.annotation_labels import feature_annotations, peak_annotations


def _data(masses=(700., 500., 600., 900.)):
    ids = [f"f{k}" for k in range(len(masses))]
    return AnnData(X=np.ones((2, len(masses))), var=pd.DataFrame({"mz": masses}, index=ids))


def _annotated():
    data = _data()
    data.var["annotation"] = ["obsolete", "deselected", "stale", "D"]
    data.uns["annotation"] = {
        "parameters": {"ppm": 3.},
        "table": pd.DataFrame({
            "feature_id": ["f2", "f0", "f1", "f0", "f0", "other"],
            "name": ["wrong mass", "A", "B", "C", "A", "wrong id"],
            "observed_mz": [500., 700., 500., 700., 700., 600.],
            "match_level": ["MS1", "MS1", "MS/MS", "MS/MS", "MS1", "MS1"],
            "accepted": [True, True, False, True, True, True],
            "is_isotope": [False] * 6,
            "candidate_metrics": [""] * 6,
        }, index=[f"a{i}" for i in range(6)]),
    }
    return data


def test_no_inferred_names_and_no_peak_shape_change():
    data = _data()
    assert feature_annotations(data) == [""] * 4
    assert peak_annotations(data, [500., 600.]) == ["", ""]
    data.var["feature_id"] = data.var_names
    data.var["formula"] = "C21H39NO7"
    data.var["annotation_score"] = [1, 2, 3, 4]
    assert feature_annotations(data) == [""] * 4
    assert peak_annotations(data, []) == []


def test_h5ad_saved_table_accepted_only_keeps_multiple_levels(tmp_path):
    source = _annotated()
    path = tmp_path / "annotations.h5ad"
    source.write_h5ad(path)
    data = read_h5ad(path)
    table = data.uns["annotation"]["table"].copy(deep=True)
    var = data.var.copy(deep=True)
    expected = ["A [MS1] | C [MS/MS]", "", "", "D"]
    assert feature_annotations(data) == expected
    assert peak_annotations(data, data.var.mz.to_numpy()) == expected
    pd.testing.assert_frame_equal(data.var, var)
    pd.testing.assert_frame_equal(data.uns["annotation"]["table"], table)


def test_pending_rejected_isotopes_and_manual_edits():
    data = _annotated()
    t = data.uns["annotation"]["table"]
    t["accepted"] = ["no", "1", "False", "true", "0", "true"]
    t["report_level"] = ["species", "manual", "", "", "", ""]
    t.loc["a3", "is_isotope"] = True
    assert feature_annotations(data) == ["A [手动]", "", "", "D"]
    data.var["manual_annotation"] = ["manually curated", "", "", ""]
    assert feature_annotations(data)[0] == "manually curated"
    data.var["annotation_isotope"] = [True, False, False, False]
    assert feature_annotations(data)[0] == ""


@pytest.mark.parametrize("key", ["Compound Name", "identification", "annotation_name", "lipid_name", "物质名称"])
def test_common_var_names_skip_empty_or_isotope(key):
    data = _data()
    data.var[key] = pd.Categorical(["matched", pd.NA, "unidentified", "isotopologue"])
    data.var["deisotope_role"] = ["", "", "", "isotope"]
    assert feature_annotations(data) == ["matched", "", "", ""]


def test_peak_tolerance_relative_to_features_and_saved_parameters():
    data = _annotated()
    peaks = [900.0036, np.nan, 700.0014, np.inf, -1., 0.]
    assert peak_annotations(data, peaks) == ["", "", "A [MS1] | C [MS/MS]", "", "", ""]
    assert peak_annotations(data, peaks, ppm=5.)[0] == "D"
    data.uns["annotation"]["parameters"]["ppm"] = 100.
    assert peak_annotations(data, [900.006]) == [""]
    assert peak_annotations(data, [900.0045]) == ["D"]
    assert peak_annotations(data, [900.0046]) == [""]


def test_peak_matches_require_uniqueness_in_both_directions():
    data = _data((500., 500.001, 600., 700.))
    data.var["annotation"] = ["A", "", "C", "D"]
    peaks = [500., 600., 600.002, 700., 800., np.nan]
    assert peak_annotations(data, peaks) == ["", "", "", "D", "", ""]
    # Nearby unlabelled features also participate in the ambiguity check.
    assert peak_annotations(data, peaks, ppm=1.) == ["A", "C", "", "D", "", ""]
    assert peak_annotations(data, [700., 700.]) == ["", ""]
    assert peak_annotations(data, [np.nan, -1]) == ["", ""]


def test_annotations_require_stable_identity_and_missing_mz_disables_transfer():
    data = _data()
    data.var["manual_annotation"] = ["", "B", "", "D"]
    del data.var["mz"]
    assert feature_annotations(data) == ["", "B", "", "D"]
    assert peak_annotations(data, [500., 900.]) == ["", ""]
    data = _annotated()
    data.var_names = ["f0", "f0", "f2", "f3"]
    assert feature_annotations(data)[:2] == ["", ""]


@pytest.mark.parametrize("ppm", [0., -10., np.nan, np.inf, True, "bad"])
def test_bad_tolerance(ppm):
    with pytest.raises(ValueError, match="ppm"):
        peak_annotations(_data(), [500.], ppm=ppm)


def test_var_status_and_level_do_not_promote_other_names():
    data = _data()
    data.var["annotation"] = ["alpha", "beta", None, "delta"]
    data.var["annotation_match_level"] = ["MS1", "MS/MS", "MS/MS", "filtered"]
    data.var["annotation_accepted"] = [True, False, True, True]
    data.var["compound_name"] = ["", "", "gamma", ""]
    assert feature_annotations(data) == ["alpha [MS1]", "", "gamma", ""]
    data.var["manual_annotation"] = ["", "edited", "", ""]
    assert feature_annotations(data)[1] == "edited"


def test_plain_feature_ids_are_not_compound_names():
    data = _data()
    data.var["name"] = data.var_names
    assert feature_annotations(data) == [""] * 4


def test_unlabelled_overlapping_window_with_multiple_peaks_still_blocks_assignment():
    data = _data((100., 100.0006))
    data.var["annotation"] = ["A", ""]
    assert peak_annotations(data, [100.0003, 100.0008]) == ["", ""]

