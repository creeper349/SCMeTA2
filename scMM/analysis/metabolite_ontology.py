"""Local OBO indexes for metabolite enrichment, including the original LION ontology."""

from collections import defaultdict
from copy import copy
from functools import lru_cache
import gzip
from io import BytesIO
from pathlib import Path
import re

_LION_MOLECULE = re.compile(r"^[A-Za-z0-9]+\((?:[OP]-|d)?\d+:\d+")
_ROLE_RELATIONS = {"has_role", "RO:0000087", "http://purl.obolibrary.org/obo/RO_0000087"}


def _key(value):
    return " ".join(str(value).strip().split()).casefold()


def _reference(value):
    value = _key(value).replace(r"\:", ":")
    if value.startswith("inchikey="):
        return value[9:]
    chebi = re.fullmatch(r"(?:https?://purl\.obolibrary\.org/obo/)?chebi[:_ ](\d+)", value)
    if chebi:
        return "chebi:" + chebi[1]
    return re.sub(r"^lipid[ _]?maps:(lm[a-z]{2}\d+)$", r"\1", value)


def _lion_names(name):
    """Match LIPID MAPS shorthand at the most detailed supported level."""
    from scMM.util.lipids import lipid_species

    def formats(label):
        label = re.sub(r"\(\d+[ZEze](?:,\d+[ZEze])*\)", "", label)
        parts = re.fullmatch(r"([a-zA-Z0-9]+)(?:\s+|\s*\()(.+?)\)?", label.strip())
        if not parts:
            return
        head, body = parts[1].upper(), parts[2].replace("_", "/").replace(" ", "").strip("()")
        head = {"FA": "FFA", "TAG": "TG", "DAG": "DG"}.get(head, head)
        if head in {"LPC", "LPE", "LPI", "LPS", "LPG", "LPA"}:
            head, body = head[1:], body + "/0:0"
        if head in {"SM", "CER", "HEXCER", "HEX2CER", "SHEXCER"}:
            if "/" not in body:
                body = body.removeprefix("d").removesuffix(";O2")
            else:
                body = re.sub(r"^(\d+:\d+);O2/", r"d\1/", body)
        yield f"{head}({body})"
        if "/" in body and re.fullmatch(r"\d+:\d+(/\d+:\d+)+", body):
            chains = sorted(body.split("/"), key=lambda s: (s == "0:0", *map(int, s.split(":"))))
            yield f"{head}({'/'.join(chains)})"

    yield from formats(name)
    if ":" in name and (species := lipid_species(name)):
        yield from formats(species)


class MetaboliteOntology:
    """An indexed ontology with optional explicit compound-to-class associations."""

    def __init__(self, stream, include_roles):
        import fastobo

        frames = fastobo.iter(stream, threads=1)
        header = {c.raw_tag(): c.raw_value() for c in frames.header()}
        self.version = header.get("data-version") or header.get("date", "")
        self.is_lion = _key(header.get("default-namespace", "")) == "lion"
        self.names = {}
        self.parents = {}
        self._ids = {}
        self._aliases = defaultdict(list)
        self._refs = defaultdict(list)
        self._associations = {}
        for term in frames:
            if not isinstance(term, fastobo.term.TermFrame):
                continue
            term_id = str(term.id)
            parents, aliases, refs, alt_ids = [], [], [], []
            label = term_id
            for clause in term:
                tag = clause.raw_tag()
                if tag == "is_obsolete" and clause.obsolete:
                    break
                if tag == "name":
                    label = clause.name
                elif tag == "is_a":
                    parents.append(str(clause.term))
                elif tag == "relationship" and include_roles and str(clause.typedef) in _ROLE_RELATIONS:
                    parents.append(str(clause.term))
                elif tag == "alt_id":
                    alt_ids.append(str(clause.alt_id))
                elif tag == "synonym" and clause.synonym.scope == "EXACT":
                    aliases.append(clause.synonym.desc)
                elif tag == "xref":
                    refs.append(str(clause.xref.id))
                elif tag == "property_value" and str(clause.property_value.relation).lower().endswith("inchikey"):
                    refs.append(str(clause.property_value.value))
            else:
                self.names[term_id] = label
                self.parents[term_id] = tuple(parents)
                for key in [term_id, *alt_ids]:
                    self._ids[_key(key)] = term_id
                for alias in {label, *aliases}:
                    self._aliases[_key(alias)].append(term_id)
                for ref in refs:
                    self._refs[_reference(ref)].append(term_id)
        if not self.names:
            raise ValueError("The OBO file contains no active terms.")
        self.roots = {key for key, parents in self.parents.items() if not parents}
        self.is_lion = self.is_lion or self.names.get("LION:0000171") == "PC(34:1)"

    def terms_for(self, term_id):
        """Return this term and its reachable superclasses, once per category."""
        pending = [term_id]
        seen = set()
        while pending:
            node = pending.pop()
            if node not in seen and node in self.names:
                seen.add(node)
                pending.extend(self.parents[node])
        if self.is_lion:
            # LION connects a chain-resolved molecule through its sum composition.
            # Both levels represent lipids, not classes to test.
            return {t for t in seen - self.roots if not _LION_MOLECULE.match(self.names[t])}
        return seen

    def _association_ids(self, name, database_id, feature_id):
        for field, value in [("feature_id", feature_id), ("compound_id", database_id), ("name", name)]:
            key = str(value).strip() if field == "feature_id" else _key(value)
            if key and (ids := self._associations.get((field, key))):
                return sorted(ids)
        return []

    def resolve(self, name="", *, database_id="", chebi_id="", inchikey="", feature_id=""):
        """Return direct ontology IDs. Names may be ambiguous across multiple terms."""
        if self._associations and (ids := self._association_ids(name, database_id, feature_id)):
            return ids
        for value in (chebi_id, database_id, inchikey, name):
            if not value:
                continue
            ref = _reference(value)
            if ref.isdigit() and (value == chebi_id or "chebi:" + ref in self._ids):
                ref = "chebi:" + ref
            if ref in self._ids:
                return [self._ids[ref]]
            if ref in self._refs:
                return sorted(set(self._refs[ref]))
        label = str(name).strip()
        if ids := self._aliases.get(_key(label)):
            return sorted(set(ids))
        if self.is_lion:
            for candidate in _lion_names(label):
                if ids := self._aliases.get(_key(candidate)):
                    return sorted(set(ids))
        return []

    def match(self, name="", *, database_id="", chebi_id="", inchikey="", feature_id=""):
        """Union explicit class assignments; keep shared categories for ambiguous names."""
        if self._associations and (ids := self._association_ids(name, database_id, feature_id)):
            return set().union(*(self.terms_for(i) for i in ids))
        ids = self.resolve(name, database_id=database_id, chebi_id=chebi_id, inchikey=inchikey)
        return set.intersection(*(self.terms_for(i) for i in ids)) if ids else set()


def _read_obo(stream, include_roles):
    try:
        return MetaboliteOntology(stream, include_roles)
    except SyntaxError as exc:
        # fastobo requires a final newline, sometimes missing from hand-written OBO files.
        if exc.msg != "expected EOL":
            raise
        stream.seek(0)
        return MetaboliteOntology(BytesIO(stream.read() + b"\n"), include_roles)


@lru_cache(maxsize=2)
def _load_index(source, revision, include_roles):
    with (BytesIO(source) if isinstance(source, bytes) else source.open("rb")) as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
        stream.seek(0)
        if compressed:
            with gzip.GzipFile(fileobj=stream) as raw:
                return _read_obo(raw, include_roles)
        return _read_obo(stream, include_roles)


def load_ontology(source, associations=None, *, include_roles=False):
    """Load OBO(.gz) from a local path, uploaded bytes or Streamlit UploadedFile."""
    if hasattr(source, "getvalue"):
        source = source.getvalue()
    revision = None
    if not isinstance(source, bytes):
        source = Path(source).resolve()
        revision = source.stat().st_mtime_ns
    result = copy(_load_index(source, revision, include_roles))
    if associations is not None:
        columns = [c for c in ("feature_id", "compound_id", "name") if c in associations]
        if not columns or "term_id" not in associations:
            raise ValueError("Mapping requires term_id and a feature_id, compound_id or name column.")
        mappings = defaultdict(set)
        for column in columns:
            for value, key in associations[[column, "term_id"]].dropna().itertuples(index=False, name=None):
                if term_id := result._ids.get(_reference(key)):
                    label = str(value).strip() if column == "feature_id" else _key(value)
                    mappings[column, label].add(term_id)
        if not mappings:
            raise ValueError("The mapping contains no term IDs found in this ontology.")
        result._associations = mappings
    return result
