from io import BytesIO
from pathlib import Path
import gzip

import pandas as pd
import pytest

from scMM.analysis.metabolite_ontology import load_ontology


LION = Path(__file__).resolve().parents[1] / "lib" / "LION.obo"
OBO = b"""format-version: 1.2
data-version: fixture
ontology: example

[Term]
id: CHEBI:1
name: structural group

[Term]
id: CHEBI:2
name: one
synonym: "Shared" EXACT []
synonym: "D-One" EXACT []
synonym: "anything" RELATED []
alt_id: CHEBI:9999
xref: LIPID_MAPS:LMGP00001234
property_value: http://purl.obolibrary.org/obo/chebi/inchikey "ABCDEFGHIJKLMN-ABCDEFGHIJ-A" xsd:string
is_a: CHEBI:1
relationship: has_role CHEBI:5
relationship: is_enantiomer_of CHEBI:3

[Term]
id: CHEBI:3
name: two
synonym: "Shared" EXACT []
is_a: CHEBI:1

[Term]
id: CHEBI:4
name: obsolete compound
is_obsolete: true

[Term]
id: CHEBI:5
name: biological role
"""


def test_obo_reads_local_upload_and_preserves_ambiguity(tmp_path):
    p = tmp_path / "test.obo.gz"
    p.write_bytes(gzip.compress(OBO))
    for source in (OBO, p, BytesIO(p.read_bytes()), OBO.rstrip()):
        index = load_ontology(source)
        assert index.version == "fixture"
        assert not index.is_lion
        assert index.match("D-one") == {"CHEBI:1", "CHEBI:2"}
        assert index.match("shared") == {"CHEBI:1"}
        assert index.resolve("Shared") == ["CHEBI:2", "CHEBI:3"]
        assert index.resolve("obsolete compound") == index.resolve("anything") == []


def test_identifiers_and_relationships():
    index = load_ontology(OBO, include_roles=True)
    for kwargs in ({"database_id": "LMGP00001234"}, {"chebi_id": 2}, {"database_id": "chebi:9999"},
                   {"inchikey": "ABCDEFGHIJKLMN-ABCDEFGHIJ-A"}, {"name": "CHEBI_2"}):
        assert index.resolve(**kwargs) == ["CHEBI:2"]
    assert index.match("one") == {"CHEBI:1", "CHEBI:2", "CHEBI:5"}
    assert "CHEBI:5" not in load_ontology(OBO).match("one")


def test_explicit_class_associations_are_unioned_per_feature_and_not_cached():
    associations = pd.DataFrame({"feature_id": ["f1", "f1", "f2"], "term_id": ["CHEBI:2", "CHEBI:5", "CHEBI:3"]})
    index = load_ontology(OBO, associations)
    assert index.match("two", feature_id="f1") == {"CHEBI:1", "CHEBI:2", "CHEBI:5"}
    assert index.match("unknown", feature_id="f2") == {"CHEBI:1", "CHEBI:3"}
    assert index.match("unknown", feature_id="F2") == set()
    assert load_ontology(OBO).match("unknown", feature_id="f1") == set()
    for key in ["name", "compound_id"]:
        index = load_ontology(OBO, associations.rename(columns={"feature_id": key}))
        assert index.match(**{"name" if key == "name" else "database_id": "f1"}) == {"CHEBI:1", "CHEBI:2", "CHEBI:5"}
    with pytest.raises(ValueError, match="term_id"):
        load_ontology(OBO, associations.drop(columns="term_id"))


@pytest.mark.skipif(not LION.exists(), reason="LION supplementary data not installed")
def test_published_lion_and_structural_resolution():
    index = load_ontology(LION)
    assert index.is_lion
    assert index.resolve("PC 34:1") == ["LION:0000171"]
    assert index.resolve("PC 40:10") == ["LION:0002570"]
    assert index.resolve("PC 16:0/18:1(9Z)") == index.resolve("PC 18:1_16:0") == ["LION:0003025"]
    terms = index.match("PC 34:1")
    assert "LION:0000030" in terms
    assert not terms.intersection(index.roots | {"LION:0000171", "LION:0002882", "LION:0002922"})
    assert terms < index.match("PC 16:0/18:1")
    assert "LION:0002882" in index.match("PC 16:0/18:1")
    for shorthand, label in [
        ("LPC 16:0", "PC(16:0/0:0)"), ("FA 18:1", "FFA(18:1)"), ("SM 34:1;O2", "SM(34:1)"),
        ("Cer 34:1;O2", "Cer(34:1)"), ("PE P-34:1", "PE(P-34:1)"), ("TG 52:3", "TG(52:3)"),
    ]:
        assert index.resolve(shorthand) == index.resolve(label) != []
    assert index.resolve("Cer t18:1/16:0") == []
    assert index.resolve("Unclassified") == []
