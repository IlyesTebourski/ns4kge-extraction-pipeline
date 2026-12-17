"""RDF of the GNN study: the judge-confirmed configurations of the ten articles,
typed with the GNN module of the ontology.

Input: validation/judge/G00x.json (normalized configurations seen by the judge,
none rejected), articles.csv, parse_log.csv, runs/opus-5-5_gnn/.
Output: ns4kge_gnn_study.ttl

Run from the pipeline repository:
    GNN_DIR=../ns4kge-kg/gnn uv run python gnn/gnn_to_rdf.py
"""

import csv
import json
import os
from decimal import Decimal
from pathlib import Path

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, PROV, SKOS

# Study folder (runs/, validation/, articles.csv...): next to this script, or GNN_DIR.
HERE = Path(os.environ.get("GNN_DIR") or Path(__file__).resolve().parent)
RUN = HERE / "runs" / "opus-5-5_gnn"
CORE = Namespace("https://w3id.org/ns4kge/core#")
GNN = Namespace("https://w3id.org/ns4kge/gnn#")
ID = "https://w3id.org/ns4kge/id/"
ABSENT = {"-", "unknown"}
BOUNDED = {"accuracy"}  # stored as proportions, as in the KG
# Concepts the KGE vocabulary does not define.
TASKS = {"Graph Classification": "graph-classification", "Graph Regression": "graph-regression"}
METRICS = {"accuracy": "Accuracy", "mae": "MAE"}


def iri(*parts: str) -> URIRef:
    return URIRef(ID + "/".join(parts))


def value(raw: str, metric: str) -> Decimal:
    v = Decimal(raw.rstrip("%").replace(",", "").strip())
    if metric in BOUNDED and (raw.endswith("%") or v > 1):
        v = v / 100
    return v


def main() -> None:
    g = Graph()
    for p, ns in [("ns4kge", CORE), ("ns4kge-gnn", GNN), ("prov", PROV), ("skos", SKOS), ("dcterms", DCTERMS)]:
        g.bind(p, ns)
    meta = {r["id"]: r for r in csv.DictReader(open(HERE / "articles.csv", encoding="utf-8-sig"))}
    parse = {r["id"]: r for r in csv.DictReader(open(HERE / "parse_log.csv", encoding="utf-8-sig"))}
    run = json.loads((RUN / "run.json").read_text())
    started = {}
    for line in (RUN / "log.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("stream") == "tables":
            started[e["article_iri"]] = e["timestamp_utc"]

    agent = iri("agent", "claude-opus-5-5")
    g.add((agent, RDF.type, CORE.LLMAgent))
    g.add((agent, CORE.modelId, Literal(run["model_config"]["model"], datatype=XSD.string)))
    for label, s in TASKS.items():
        t = iri("task", s)
        g.add((t, RDF.type, CORE.Task))
        g.add((t, SKOS.prefLabel, Literal(label, lang="en")))
        g.add((t, SKOS.inScheme, iri("scheme", "task")))
    mae = iri("metric", "mae")
    g.add((mae, RDF.type, CORE.Metric))
    g.add((mae, SKOS.prefLabel, Literal("MAE", lang="en")))
    g.add((mae, SKOS.altLabel, Literal("Mean Absolute Error", lang="en")))
    g.add((mae, SKOS.inScheme, iri("scheme", "metric")))

    n = 0
    for f in sorted((HERE / "validation" / "judge").glob("G*.json")):
        j = json.loads(f.read_text())
        aid = j["article"]
        art = iri("article", aid.lower())
        m = meta[aid]
        g.add((art, RDF.type, CORE.Article))
        g.add((art, DCTERMS.title, Literal(m["title"], datatype=XSD.string)))
        g.add((art, DCTERMS.issued, Literal(m["year"], datatype=XSD.gYear)))
        g.add((art, RDFS.seeAlso, URIRef(f"https://arxiv.org/abs/{m['arxiv']}")))

        md = parse[aid]["md_sha256"]
        doc = iri("parsed", aid.lower(), md[:12])
        g.add((doc, RDF.type, CORE.ParsedDocument))
        g.add((doc, DCTERMS.identifier, Literal(f"sha256:{md}", datatype=XSD.string)))
        g.add((doc, PROV.wasDerivedFrom, art))
        g.add((doc, CORE.parser, Literal(f"LlamaParse ({parse[aid]['tier']}, {parse[aid]['version']})", datatype=XSD.string)))

        act = iri("run", "opus-5-5_gnn", aid.lower(), "tables")
        g.add((act, RDF.type, CORE.ExtractionRun))
        g.add((act, PROV.startedAtTime, Literal(started[aid], datatype=XSD.dateTime)))
        g.add((act, PROV.used, doc))
        g.add((act, PROV.wasAssociatedWith, agent))
        g.add((act, CORE.inputStream, Literal("tables")))
        g.add((act, CORE.maxTokens, Literal(run["model_config"]["max_tokens"], datatype=XSD.integer)))
        g.add((act, CORE.pipelineVersion, Literal(run["pipeline_version"], datatype=XSD.string)))
        g.add((act, CORE.promptVersion, Literal("tables_v3.1 (GNN)", datatype=XSD.string)))

        for line in j["lines"]:
            if line["canary"]:
                continue
            task, ds, metric, model, pool, _ = line["key"]
            show = line["show"]
            n += 1
            cfg = iri("configuration", "gnn", aid.lower(), str(line["id"]))
            g.add((art, CORE.hasConfiguration, cfg))
            g.add((cfg, RDF.type, CORE.Configuration))
            g.add((cfg, PROV.wasGeneratedBy, act))
            g.add((cfg, CORE.hasTask, iri("task", TASKS[task])))
            d = iri("dataset", ds)
            g.add((d, RDF.type, CORE.Dataset))
            g.add((d, RDFS.label, Literal(show["dataset"])))
            g.add((cfg, CORE.hasDataset, d))
            g.add((cfg, CORE.hasMetric, iri("metric", metric)))
            g.add((cfg, CORE.result, Literal(value(show["val"], metric), datatype=XSD.decimal)))
            for slug, label, kind, cls, prop in [
                (model, show["model"], "gnn-model", GNN.GNNModel, GNN.hasGNNModel),
                (pool, show["ns"], "pooling-method", GNN.PoolingMethod, GNN.hasPoolingMethod),
            ]:
                if slug in ABSENT:
                    continue
                c = iri(kind, slug)
                g.add((c, RDF.type, cls))
                g.add((c, RDF.type, CORE.Component))
                if (c, RDFS.label, None) not in g:
                    g.add((c, RDFS.label, Literal(label)))
                g.add((cfg, prop, c))
                g.add((cfg, CORE.hasComponent, c))  # materialized super-property

    out = HERE / "ns4kge_gnn_study.ttl"
    g.serialize(out, format="turtle")
    print(f"{n} configurations, {len(g)} triples -> {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
