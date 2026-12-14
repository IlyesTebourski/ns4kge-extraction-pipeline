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

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import SKOS

ID = "https://w3id.org/ns4kge/id/"
BOUNDED = f"{ID}collection/bounded-metric"
LOWER_IS_BETTER = f"{ID}collection/lower-is-better-metric"
NUM_RE = re.compile(r"-?\d*\.?\d+(?:[eE][-+]?\d+)?")
SCI_RE = re.compile(r"(-?\d*\.?\d+)[×xX*·]10\^?\{?(-?\d+)")
HITS_RE = re.compile(r"^(hits?|h)\s*(@|at)\s*(\d+)\b", re.IGNORECASE)


def slug(s: str) -> str:
    """Normalise a string into one kebab-case IRI path segment."""
    text = str(s).lower().replace("%", " percent ")
    text = re.sub(r"(?<=[a-z0-9])\+(?![a-z0-9])", " plus ", text)   # HaSa+ != HaSa, FB15K+ != FB15K
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text)).strip("-")


def resolve_chains(aliases: dict) -> dict:
    """Follow alias chains (a -> b -> c) to their end; a chain that reaches null is null."""
    out = {}
    for k in aliases:
        x, seen = k, set()
        while x in aliases and x not in seen and aliases[x] != x:
            seen.add(x)
            x = aliases[x]
            if x is None:
                break
        out[k] = x
    return out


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
        members = lambda coll: {str(m).rsplit("/", 1)[1]
                                for m in g.objects(URIRef(coll), SKOS.member)}
        self.bounded = members(BOUNDED)
        self.lower_better = members(LOWER_IS_BETTER)
        self.bounded_hits = True  # every Hits@k is bounded

        a = json.loads(Path(aliases_path).read_text(encoding="utf-8"))
        self.datasets = [(re.compile(rx), lab) for rx, lab in a["datasets"].items()]
        self.kge_aliases = resolve_chains(a["kge_model_aliases"])
        self.ns_aliases = resolve_chains(a["ns_method_aliases"])
        self.ns_category = a["ns_category"]
        self.kge_family = a["kge_family"]
        # Known names without hyphens, so that "DIST-MULT" or "KB_LRN" reach DistMult / KBLRN.
        self.compact = {kind: {k.replace("-", ""): k for k in sorted(known, key=len)}
                        for kind, known in (
                            ("kge", {v for v in self.kge_aliases.values() if v} | set(self.kge_family)),
                            ("ns", {v for v in self.ns_aliases.values() if v} | set(self.ns_category)))}
        self.metric_aliases = a.get("metric_aliases", {})
        self.hardware_rx = [(re.compile(rx), canon) for rx, canon in a.get("hardware", {}).items()]
        self.setting_aliases = {"optimizer": a.get("optimizer_aliases", {}),
                                "loss-function": a.get("loss_function_aliases", {})}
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
        if slug(name) in self.metric_aliases and self.metric_aliases[slug(name)] is None:
            return None                                  # excluded metric (aliases.json)
        m = HITS_RE.match(name)
        if m:
            k = m.group(3)
            return f"hits-{k}", f"Hits@{k}"
        hit = self.labels["metric"].get(slug(re.sub(r"\(.*?\)", "", name)))
        if hit:
            return hit
        self._note("metric", name)
        return slug(name), name

    def is_excluded_metric(self, name: str) -> bool:
        return bool(name) and self.metric_aliases.get(slug(clean_label(name)), "") is None

    def lower_is_better(self, metric_slug: str) -> bool:
        return metric_slug in self.lower_better

    def is_bounded(self, metric_slug: str) -> bool:
        return metric_slug in self.bounded or metric_slug.startswith("hits-")

    def dataset(self, name: str) -> tuple[str, str] | None:
        if not name:
            return None
        label = clean_label(name).lstrip("#").strip()
        # time-aware filtering is the standard protocol of temporal KGs: same dataset
        label = re.sub(r"(?i)\s*-\s*(time-)?aware filtered$", "", label)
        low = re.sub(r"\s*\(.*?\)\s*$", "", label.lower())
        for rx, canon in self.datasets:
            if rx.fullmatch(low):
                return (slug(canon), canon) if canon else None
        return slug(label), label

    def is_excluded_dataset(self, name: str) -> bool:
        return bool(name and name.strip()) and self.dataset(name) is None

    # ── components ───────────────────────────────────────────────────────────
    def kge_model(self, name: str) -> tuple[str, str] | None:
        if not name or slug(name) in ("", "unknown", "none"):
            return None
        s = slug(name)
        if s in self.kge_aliases:
            target = self.kge_aliases[s]
            return (target, clean_label(name)) if target else None   # null = not a KGE model
        return self.compact["kge"].get(s.replace("-", ""), s), clean_label(name)

    def ns_method(self, name: str) -> tuple[str, str] | None:
        if not name:
            return None
        s = slug(name)
        if re.fullmatch(r"unknown(-\d+)?|none", s):
            return None
        if s in self.ns_aliases:
            target = self.ns_aliases[s]
            return (target, clean_label(name)) if target else None
        return self.compact["ns"].get(s.replace("-", ""), s), clean_label(name)

    def hardware(self, name: str) -> str:
        """Canonical device name (first matching regex of aliases.json), else the value as reported."""
        label = clean_label(name)
        low = re.sub(r"\((?:r|tm)\)|[®™()]", " ", label.lower())
        low = re.sub(r"\s+", " ", low).strip()
        for rx, canon in self.hardware_rx:
            m = rx.search(low)
            if m:
                return re.sub(r"\\(\d)", lambda g: (m.group(int(g.group(1))) or "").upper(), canon).strip()
        return label

    def setting_concept(self, kind: str, name: str) -> tuple[str, str] | None:
        """Optimizer or loss function: (slug, label); None if the alias drops it."""
        s = slug(name)
        s = self.setting_aliases[kind].get(s, s)
        return (s, clean_label(name)) if s else None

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
