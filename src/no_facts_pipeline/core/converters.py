"""
core/converters.py

Extraction outputs (runs/<run_id>/<ARTICLE>/{body,tables}.json + log.jsonl)
-> RDF graph conforming to NS4KGE V3 (core + kge modules).

Choices:
- Super-properties and super-classes are materialised (ns4kge:hasComponent next
  to ns4kge-kge:hasKGEModel, ns4kge:Component next to ns4kge-kge:KGEModel...) and
  the property chains usesDataset / evaluatesComponent too, so generic queries
  and SHACL work without a reasoner.
- A configuration is identified by its content (article, components, dataset,
  task, metric, result).
- Tasks form a closed list, the task concepts of the vocabulary: a configuration
  whose task is not in it is rejected. An inductive evaluation is a task of its
  own (Inductive Link Prediction, skos:broader Link Prediction). The same configuration extracted by
  several runs is ONE node with several prov:wasGeneratedBy; nothing is dropped
  silently: every rejected item is counted in the conversion report.
- Article metadata (title, year, DOI, OpenAlex) comes from the corpus table, not
  from the LLM.
"""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from rdflib import RDF, RDFS, XSD, Graph, Literal, URIRef
from rdflib.namespace import DCTERMS, PROV, SKOS

from no_facts_pipeline.core.schema import CHECKS
from no_facts_pipeline.core.normalize import Normalizer, format_decimal, slug, to_proportions
from no_facts_pipeline.core.uris import BIBO, CORE, KGE, iri

REPO_RE = re.compile(r"https?://(?:www\.)?(github|gitlab)\.com/([\w.-]+)/([\w.-]+)", re.I)
# An evaluation is transductive unless the extraction or the dataset name says otherwise;
# an inductive split is often only visible in the dataset name ("WN18RR v1", "fb237_v2", "Wikidata5M-Ind", "NELL-995-ind").
INDUCTIVE_NAME_RE = re.compile(r"(?i)(?:^|[^a-z])(?:ind|inductive)(?:[^a-z]|$)|(?:^|[^a-z0-9])v[1-4](?:[^0-9]|$)")
TOP_K = 3
PERCENT_RE = re.compile(r"\s*[-+]?\d[\d.,]*\s*%\s*$")
COUNTRIES_RE = re.compile(r"(?i)countries|^s[123]$")


def select_rows(entries: list[dict], lower_is_better) -> list[dict]:
    """The selection rule of the tables prompt, applied again in code so that it
    does not depend on the model:
    1) one score per (KGE model, NS method, task, dataset, metric): the best,
       whatever table it comes from;
    2) per (task, dataset, metric): the TOP_K best scores (ties with the
       last one kept);
    3) every KGE model and NS method with no score kept anywhere in the article gets
       ONE more score: the one where it ranks closest to the top of its group (ties:
       first in input order).
    Each entry: {"key": (kge, ns, task, dataset, metric), "metric": slug, "value": Decimal}."""
    def better(a, b):
        return a["value"] < b["value"] if lower_is_better(a["metric"]) else a["value"] > b["value"]
    order = {id(e): i for i, e in enumerate(entries)}
    best = {}
    for e in entries:
        if e["key"] not in best or better(e, best[e["key"]]):
            best[e["key"]] = e
    groups = defaultdict(list)
    for e in best.values():
        groups[e["key"][2:]].append(e)
    kept, rest = [], []
    for grp in groups.values():
        sign = 1 if lower_is_better(grp[0]["metric"]) else -1
        grp.sort(key=lambda e: (sign * e["value"], order[id(e)]))
        last = sign * grp[min(TOP_K, len(grp)) - 1]["value"]
        for e in grp:
            rank = sum(sign * o["value"] < sign * e["value"] for o in grp)
            (kept if sign * e["value"] <= last else rest).append((rank, order[id(e)], e))
    seen = {c for _, _, e in kept for c in e["key"][:2] if c}
    for rank, i, e in sorted(rest, key=lambda t: t[:2]):
        if any(c and c not in seen for c in e["key"][:2]):
            kept.append((rank, i, e))
            seen.update(c for c in e["key"][:2] if c)
    return [e for _, _, e in sorted(kept, key=lambda t: t[1])]


SCHEME = {"task": "task", "metric": "metric", "optimizer": "optimizer",
          "loss-function": "loss-function"}
CONCEPT_CLASS = {"task": CORE.Task, "metric": CORE.Metric, "optimizer": CORE.Optimizer,
                 "loss-function": CORE.LossFunction}
COMPONENT = {
    "kge-model": (KGE.KGEModel, KGE.hasKGEModel, KGE.proposesKGEModel, KGE.mentionsKGEModel),
    "ns-method": (KGE.NSMethod, KGE.hasNSMethod, KGE.proposesNSMethod, KGE.mentionsNSMethod),
}
FAMILY_PATH = {"kge-model": "kge-family", "ns-method": "ns-category"}


def dec(v: Decimal) -> Literal:
    return Literal(format_decimal(v), datatype=XSD.decimal)


def load_corpus(path: str | Path) -> dict[str, dict]:
    with Path(path).open(encoding="utf-8-sig") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def load_log(run_dir: Path) -> dict[tuple[str, str], dict]:
    """Last successful log entry per (article, stream)."""
    out = {}
    log = run_dir / "log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("ok", e.get("json_valid")) and not e.get("error"):
                out[(e["article_iri"], e["stream"])] = e
    return out


def repo_iri(url: str) -> URIRef | None:
    m = REPO_RE.search(url or "")
    if not m:
        return None
    host, owner, name = m.group(1).lower(), m.group(2), m.group(3)
    name = re.sub(r"(\.git|[.,;:]+)$", "", name)
    return URIRef(f"https://{host}.com/{owner}/{name}")


class KGBuilder:
    def __init__(self, normalizer: Normalizer, corpus: dict[str, dict]):
        self.n = normalizer
        self.corpus = corpus
        self.select = True                          # top-3 selection rule (off for the final KG)
        self.g = Graph()
        for p, ns in (("ns4kge", CORE), ("ns4kge-kge", KGE), ("bibo", BIBO), ("prov", PROV),
                      ("dcterms", DCTERMS), ("skos", SKOS)):
            self.g.bind(p, ns)
        self.labels: dict[URIRef, Counter] = defaultdict(Counter)
        self.concepts: dict[URIRef, tuple[str, str]] = {}
        self.articles: set[str] = set()
        self.report = Counter()
        self.rejected: list[dict] = []

    # ── helpers ──────────────────────────────────────────────────────────────
    def reject(self, reason: str, **ctx) -> None:
        self.report[f"rejected:{reason}"] += 1
        self.rejected.append({"reason": reason, **ctx})

    def concept(self, kind: str, slug_label: tuple[str, str]) -> URIRef:
        s, label = slug_label
        node = iri(kind, s)
        self.concepts.setdefault(node, (kind, label))
        return node

    def component(self, kind: str, name: str) -> URIRef | None:
        norm = self.n.kge_model(name) if kind == "kge-model" else self.n.ns_method(name)
        if not norm:
            return None
        s, label = norm
        node = iri(kind, s)
        cls = COMPONENT[kind][0]
        self.g.add((node, RDF.type, cls))
        self.g.add((node, RDF.type, CORE.Component))
        self.labels[node][label] += 1
        fam = self.n.family_of(kind, s)
        if fam:
            self.g.add((node, CORE.hasFamily, iri(FAMILY_PATH[kind], fam)))
        return node

    def dataset(self, name: str) -> URIRef | None:
        norm = self.n.dataset(name)
        if not norm:
            return None
        node = iri("dataset", norm[0])
        self.g.add((node, RDF.type, KGE.KGDataset))
        self.g.add((node, RDF.type, CORE.Dataset))
        self.labels[node][norm[1]] += 1
        return node

    # ── article, provenance ──────────────────────────────────────────────────
    def article(self, art_id: str) -> URIRef:
        node = iri("article", art_id.lower())
        if art_id in self.articles:
            return node
        self.articles.add(art_id)
        g = self.g
        g.add((node, RDF.type, CORE.Article))
        meta = self.corpus.get(art_id)
        if meta is None:
            self.reject("article-not-in-corpus-table", article=art_id)
            return node
        g.add((node, DCTERMS.title, Literal(meta["titre"].strip(), datatype=XSD.string)))
        if meta.get("annee", "").strip().isdigit():
            g.add((node, DCTERMS.issued, Literal(meta["annee"].strip(), datatype=XSD.gYear)))
        if meta.get("doi", "").strip():
            g.add((node, BIBO.doi, Literal(meta["doi"].strip().lower(), datatype=XSD.string)))
        if meta.get("openalex_id", "").strip():
            g.add((node, RDFS.seeAlso, URIRef(f"https://openalex.org/{meta['openalex_id'].strip()}")))
        return node

    def extraction_run(self, run_id: str, art_id: str, stream: str, log: dict,
                       run_meta: dict) -> URIRef:
        g = self.g
        node = iri("run", run_id, art_id.lower(), stream)
        # one parsed document per (article, Markdown file): runs on different parses stay distinct
        parsed = iri("parsed", art_id.lower(), (log.get("input_md_sha256") or "unknown")[:12])
        g.add((parsed, RDF.type, CORE.ParsedDocument))
        g.add((parsed, PROV.wasDerivedFrom, iri("article", art_id.lower())))
        g.set((parsed, CORE.parser, Literal(log.get("parser", "unknown"), datatype=XSD.string)))
        if log.get("input_md_sha256"):
            g.set((parsed, DCTERMS.identifier, Literal(f"sha256:{log['input_md_sha256']}", datatype=XSD.string)))
        model_id = log.get("model_returned") or log["model_requested"]
        agent = iri("agent", slug(model_id))
        g.add((agent, RDF.type, CORE.LLMAgent))
        g.set((agent, CORE.modelId, Literal(model_id, datatype=XSD.string)))
        g.add((node, RDF.type, CORE.ExtractionRun))
        g.add((node, PROV.startedAtTime, Literal(log["timestamp_utc"], datatype=XSD.dateTime)))
        g.add((node, CORE.promptVersion, Literal(log["prompt_version"], datatype=XSD.string)))
        g.add((node, CORE.pipelineVersion, Literal(log["pipeline_version"], datatype=XSD.string)))
        g.add((node, CORE.inputStream, Literal(stream)))  # plain: matches sh:in in rdflib
        sent = log.get("params_sent", {})
        if sent.get("temperature") is not None:
            g.add((node, CORE.temperature, dec(Decimal(str(sent["temperature"])))))
        mt = sent.get("max_tokens", sent.get("max_completion_tokens"))
        if mt is not None:
            g.add((node, CORE.maxTokens, Literal(int(mt), datatype=XSD.integer)))
        g.add((node, PROV.used, parsed))
        g.add((node, PROV.wasAssociatedWith, agent))
        return node

    # ── body stream ──────────────────────────────────────────────────────────
    def body(self, art_id: str, run_id: str, data: dict, run_node: URIRef) -> None:
        g, art = self.g, self.article(art_id)
        for kind, key_p, key_m in (("ns-method", "proposedNSMethods", "mentionedNSMethods"),
                                   ("kge-model", "proposedKGEModels", "mentionedKGEModels")):
            _, _, p_prop, m_prop = COMPONENT[kind]
            proposed = set()
            for name in data.get(key_p) or []:
                c = self.component(kind, name)
                if c:
                    proposed.add(c)
                    g.add((art, p_prop, c))
                    g.add((art, CORE.proposesComponent, c))
            for name in data.get(key_m) or []:
                c = self.component(kind, name)
                if c and c not in proposed:
                    g.add((art, m_prop, c))
                    g.add((art, CORE.mentionsComponent, c))

        for r in data.get("codeRepositories") or []:
            url = r.get("url") if isinstance(r, dict) else r
            node = repo_iri(url)
            if node:
                g.add((art, CORE.codeRepository, node))
            elif url:
                self.reject("code-repository-not-github-gitlab", article=art_id, value=url)

        ts = data.get("trainingSettings") or {}
        node = iri("training-settings", art_id.lower(), run_id)
        g.add((node, RDF.type, CORE.ReportedTrainingSettings))
        g.add((node, PROV.wasGeneratedBy, run_node))
        g.add((art, CORE.hasTrainingSettings, node))
        for key, prop, integer in (("learningRate", CORE.learningRate, False),
                                   ("epochs", CORE.epochs, True),
                                   ("batchSize", CORE.batchSize, True),
                                   ("embeddingDimension", KGE.embeddingDimension, True),
                                   ("nsRatio", KGE.nsRatio, False)):
            for raw in ts.get(key) or []:
                v = self.n.parse_score(raw)
                if v is None or v <= 0 or (integer and v != v.to_integral_value()):
                    self.reject(f"training-{key}-unparsable", article=art_id, value=raw)
                    continue
                g.add((node, prop, Literal(int(v), datatype=XSD.integer) if integer else dec(v)))
                g.add((node, CORE.trainingParameter, Literal(int(v), datatype=XSD.integer) if integer else dec(v)))
        for key, prop, kind in (("optimizers", CORE.hasOptimizer, "optimizer"),
                                ("lossFunctions", CORE.hasLossFunction, "loss-function")):
            for name in ts.get(key) or []:
                c = self.n.setting_concept(kind, name) if name and name.strip() else None
                if c:
                    g.add((node, prop, self.concept(kind, c)))
        for hw in ts.get("hardware") or []:
            if hw and hw.strip():
                lit = Literal(self.n.hardware(hw), datatype=XSD.string)
                g.add((node, CORE.hardware, lit))
                g.add((node, CORE.trainingParameter, lit))

    # ── tables stream ────────────────────────────────────────────────────────
    def tables(self, art_id: str, data: dict, run_node: URIRef) -> None:
        g, art = self.g, self.article(art_id)
        rows = []
        for cfg in data.get("Configurations") or []:
            ctx = {"article": art_id, "row": cfg}
            task = self.n.task(cfg.get("Task") or "")
            metric = self.n.metric(cfg.get("Metric") or "")
            ds = cfg.get("Dataset") or ""
            value = self.n.parse_score(cfg.get("result"))
            if task and task[0] not in {s for s, _ in self.n.labels["task"].values()}:
                self.reject("configuration-task-out-of-scope", **ctx)
                continue
            if self.n.is_excluded_dataset(ds):
                self.reject("configuration-not-a-dataset", **ctx)
                continue
            if self.n.is_excluded_metric(cfg.get("Metric") or ""):
                self.reject("configuration-metric-excluded", **ctx)
                continue
            if not task or not metric or not ds.strip():
                self.reject("configuration-missing-task-dataset-or-metric", **ctx)
                continue
            if slug(cfg.get("Metric") or "") == "auc" and COUNTRIES_RE.search(ds):
                # plain "AUC" on Countries is its standard AUC-PR (AUC-ROC stays AUC)
                metric = self.n.labels["metric"]["auc-pr"]
                self.report["metric-auc-read-as-auc-pr-on-countries"] += 1
            if value is None:
                self.reject("configuration-unparsable-result", **ctx)
                continue
            comps = [c for c in (self.component("kge-model", cfg.get("KGEModel") or ""),
                                 self.component("ns-method", cfg.get("NSMethod") or "")) if c]
            if not comps:
                self.reject("configuration-without-component", **ctx)
                continue
            rows.append((cfg, task, metric, ds, value))

        # Percentages -> proportions (bounded metrics only).
        # 1) a value written with '%' is a percentage, whatever its size;
        # 2) other values: per (table, metric), see to_proportions (above 1, or most of the group above 1).
        values = [r[4] for r in rows]
        groups = defaultdict(list)
        for i, (cfg, _, metric, _, _) in enumerate(rows):
            if not self.n.is_bounded(metric[0]):
                continue
            if PERCENT_RE.match(str(cfg.get("result"))):     # "53.5%", not "0.535 (15%)"
                values[i] = values[i] / 100
                self.report["results-percent-sign"] += 1
            else:
                groups[(cfg.get("sourceTable") or "", metric[0])].append(i)
        for idx in groups.values():
            converted = to_proportions([values[i] for i in idx])
            self.report["results-percent-inferred"] += sum(c != values[i] for i, c in zip(idx, converted))
            for i, v in zip(idx, converted):
                values[i] = v

        entries = []
        for (cfg, task, metric, ds, _), value in zip(rows, values):
            if self.n.is_bounded(metric[0]) and not (0 <= value <= 1):
                self.reject("configuration-bounded-result-out-of-range", article=art_id, row=cfg)
                continue
            kge = self.component("kge-model", cfg.get("KGEModel") or "")
            ns = self.component("ns-method", cfg.get("NSMethod") or "")
            dset = self.dataset(ds)
            inductive = (cfg.get("EvaluationSetting") or "").strip().lower() == "inductive"
            if not inductive and INDUCTIVE_NAME_RE.search(ds):
                inductive = True
                self.report["inductive-from-dataset-name"] += 1
            if inductive and not task[0].startswith("inductive-"):
                ind = self.n.labels["task"].get(slug(f"inductive {task[1]}"))
                if ind:
                    task = ind
                    self.report["inductive-task"] += 1
                else:                               # no inductive variant of this task
                    self.report[f"inductive-ignored-for-{task[0]}"] += 1
            entries.append({"key": (kge, ns, task, dset, metric), "metric": metric[0],
                            "value": value, "cfg": cfg})
        selected = select_rows(entries, self.n.lower_is_better) if self.select else entries
        self.report["configurations-dropped-by-selection"] += len(entries) - len(selected)

        for e in selected:
            (kge, ns, task, dset, metric), value, cfg = e["key"], e["value"], e["cfg"]
            key = "|".join([art_id, str(kge or ""), str(ns or ""), str(dset), task[0], metric[0],
                            format_decimal(value)])
            node = iri("configuration", art_id.lower(), hashlib.sha256(key.encode()).hexdigest()[:12])
            if (node, RDF.type, CORE.Configuration) in g:
                self.report["configurations-merged"] += 1
            g.add((node, RDF.type, CORE.Configuration))
            g.add((art, CORE.hasConfiguration, node))
            for c, prop in ((kge, KGE.hasKGEModel), (ns, KGE.hasNSMethod)):
                if c:
                    g.add((node, prop, c))
                    g.add((node, CORE.hasComponent, c))
                    g.add((art, CORE.evaluatesComponent, c))
            g.add((node, CORE.hasDataset, dset))
            g.add((art, CORE.usesDataset, dset))
            g.add((node, CORE.hasTask, self.concept("task", task)))
            g.add((node, CORE.hasMetric, self.concept("metric", metric)))
            g.set((node, CORE.result, dec(value)))
            if cfg.get("sourceTable"):
                g.add((node, CORE.sourceTable, Literal(str(cfg["sourceTable"]).strip(), datatype=XSD.string)))
            g.add((node, PROV.wasGeneratedBy, run_node))
            self.report["configurations"] += 1

    # ── whole runs ───────────────────────────────────────────────────────────
    def add_run(self, run_dir: Path) -> None:
        run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        run_id = run_meta["run_id"]
        logs = load_log(run_dir)
        for art_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
            art_id = art_dir.name
            for stream in ("body", "tables"):
                f = art_dir / f"{stream}.json"
                if not f.exists():
                    self.reject(f"missing-{stream}-output", article=art_id, run=run_id)
                    continue
                log = logs.get((art_id, stream))
                if log is None:
                    self.reject(f"missing-{stream}-log", article=art_id, run=run_id)
                    continue
                run_node = self.extraction_run(run_id, art_id, stream, log, run_meta)
                data = json.loads(f.read_text(encoding="utf-8"))
                errors = CHECKS[stream](data)
                if errors:
                    self.reject(f"invalid-{stream}-output", article=art_id, run=run_id, errors=errors)
                    continue
                if stream == "body":
                    self.body(art_id, run_id, data, run_node)
                else:
                    self.tables(art_id, data, run_node)
            self.report[f"articles:{run_id}"] += 1

    def finish(self) -> Graph:
        """Labels (most frequent spelling) and SKOS typing, except for terms the
        vocabulary already defines (they keep their curated labels)."""
        g, vocab = self.g, self.n.vocab
        for node, counts in self.labels.items():
            if (node, RDFS.label, None) not in vocab:
                g.set((node, RDFS.label, Literal(counts.most_common(1)[0][0])))
        for node, (kind, label) in self.concepts.items():
            if (node, SKOS.prefLabel, None) in vocab:
                continue
            g.add((node, RDF.type, CONCEPT_CLASS[kind]))
            g.add((node, RDF.type, SKOS.Concept))
            g.add((node, SKOS.inScheme, iri("scheme", SCHEME[kind])))
            g.set((node, SKOS.prefLabel, Literal(label)))
        return g


def build(run_dirs: list[Path], normalizer: Normalizer, corpus: dict,
          select: bool = True) -> tuple[Graph, dict]:
    """select=False keeps every row (the final KG keeps every judged-supported row)."""
    b = KGBuilder(normalizer, corpus)
    b.select = select
    for d in run_dirs:
        b.add_run(Path(d))
    g = b.finish()
    report = {
        "counts": dict(sorted(b.report.items())),
        "unknown_names": {k: sorted(v) for k, v in normalizer.unknown.items()},
        "rejected": b.rejected,
    }
    return g, report
