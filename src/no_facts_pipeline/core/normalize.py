"""
core/normalize.py

Deterministic normalisation of extracted names and scores. Sources:
- the ontology vocabulary (ns4kge-kge-vocab.ttl): task and metric labels
  (skos:prefLabel / skos:altLabel), bounded-metric collection;
- normalization/aliases.json: dataset regexes, model / method aliases,
  NS categories and KGE families.
Normalisation is not a revision (no PROV trace), but every unknown name is
reported so the tables can be completed.
"""

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from rdflib import Graph, Namespace
from rdflib.namespace import SKOS

ID = "https://w3id.org/ns4kge/id/"
BOUNDED = f"{ID}collection/bounded-metric"
NUM_RE = re.compile(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?")
SCI_RE = re.compile(r"(-?\d*\.?\d+)[×xX*·]10\^?\{?(-?\d+)")
HITS_RE = re.compile(r"^(hits?|h)\s*(@|at)\s*(\d+)\b", re.IGNORECASE)


def slug(s: str) -> str:
    """Normalise a string into one kebab-case IRI path segment."""
    text = str(s).lower().replace("%", " percent ")
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text)).strip("-")


def clean_label(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


class Normalizer:
    def __init__(self, vocab_path: str | Path, aliases_path: str | Path):
        g = self.vocab = Graph().parse(vocab_path)
        core = Namespace("https://w3id.org/ns4kge/core#")
        self.labels: dict[str, dict[str, tuple[str, str]]] = {"task": {}, "metric": {}}
        for kind, cls in (("task", core.Task), ("metric", core.Metric)):
            for c in g.subjects(predicate=None, object=cls):
                iri = str(c)
                if not iri.startswith(f"{ID}{kind}/"):
                    continue
                s = iri.rsplit("/", 1)[1]
                pref = str(g.value(c, SKOS.prefLabel))
                for lab in [pref, *map(str, g.objects(c, SKOS.altLabel))]:
                    self.labels[kind][slug(lab)] = (s, pref)
        self.bounded = {str(m).rsplit("/", 1)[1]
                        for m in g.objects(subject=None, predicate=SKOS.member)
                        if str(m).startswith(f"{ID}metric/")}
        self.bounded_hits = True  # every Hits@k is bounded

        a = json.loads(Path(aliases_path).read_text(encoding="utf-8"))
        self.datasets = [(re.compile(rx), lab) for rx, lab in a["datasets"].items()]
        self.kge_aliases = a["kge_model_aliases"]
        self.ns_aliases = a["ns_method_aliases"]
        self.ns_category = a["ns_category"]
        self.kge_family = a["kge_family"]
        self.unknown: dict[str, set[str]] = {}

    def _note(self, kind: str, name: str) -> None:
        self.unknown.setdefault(kind, set()).add(name)

    # ── vocabularies ─────────────────────────────────────────────────────────
    def task(self, name: str) -> tuple[str, str] | None:
        if not name:
            return None
        hit = self.labels["task"].get(slug(name))
        if hit:
            return hit
        self._note("task", name)
        return slug(name), clean_label(name)

    def metric(self, name: str) -> tuple[str, str] | None:
        if not name:
            return None
        name = clean_label(name)
        m = HITS_RE.match(name)
        if m:
            k = m.group(3)
            return f"hits-{k}", f"Hits@{k}"
        hit = self.labels["metric"].get(slug(re.sub(r"\(.*?\)", "", name)))
        if hit:
            return hit
        self._note("metric", name)
        return slug(name), name

    def is_bounded(self, metric_slug: str) -> bool:
        return metric_slug in self.bounded or metric_slug.startswith("hits-")

    def dataset(self, name: str) -> tuple[str, str] | None:
        if not name:
            return None
        label = clean_label(name)
        low = re.sub(r"\s*\(.*?\)\s*$", "", label.lower())
        for rx, canon in self.datasets:
            if rx.fullmatch(low):
                return slug(canon), canon
        return slug(label), label

    # ── components ───────────────────────────────────────────────────────────
    def kge_model(self, name: str) -> tuple[str, str] | None:
        if not name or slug(name) in ("", "unknown", "none"):
            return None
        s = slug(name)
        return self.kge_aliases.get(s, s), clean_label(name)

    def ns_method(self, name: str) -> tuple[str, str] | None:
        if not name:
            return None
        s = slug(name)
        if re.fullmatch(r"unknown(-\d+)?|none", s):
            return None
        if s in self.ns_aliases:
            target = self.ns_aliases[s]
            return (target, clean_label(name)) if target else None
        return s, clean_label(name)

    def family_of(self, kind: str, component_slug: str) -> str | None:
        table = self.ns_category if kind == "ns-method" else self.kge_family
        fam = table.get(component_slug)
        if fam is None:
            self._note(f"{kind}-family", component_slug)
        return fam

    # ── scores ───────────────────────────────────────────────────────────────
    @staticmethod
    def parse_score(raw) -> Decimal | None:
        """'34.2', '34.2%', '0.342±0.01', '.342', '1e-4', '5 × 10^-4', '1,000' -> Decimal;
        None if not a number."""
        if raw is None:
            return None
        s = str(raw).replace("−", "-").replace("–", "-").replace(" ", "")
        s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)   # thousands separator
        s = s.replace(",", ".")
        m = SCI_RE.search(s)
        try:
            if m:
                return Decimal(m.group(1)) * (Decimal(10) ** int(m.group(2)))
            m = NUM_RE.search(s)
            return Decimal(m.group(0)) if m else None
        except InvalidOperation:
            return None


def format_decimal(d: Decimal) -> str:
    """Plain decimal notation (never 1E-4, invalid in xsd:decimal)."""
    s = format(d.normalize(), "f")
    return s if s not in ("-0", "") else "0"


def to_proportions(values: list[Decimal]) -> list[Decimal]:
    """A group of results of one bounded metric in one table is a percentage
    group if any value exceeds 1; then every value of the group is divided by 100."""
    if any(v > 1 for v in values):
        return [v / 100 for v in values]
    return values
