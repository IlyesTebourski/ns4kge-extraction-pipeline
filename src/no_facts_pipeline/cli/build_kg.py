"""Build the NS4KGE V3 knowledge graph from one or several extraction runs.

    nofacts-build-kg --runs ../ns4kge-kg/runs/sonnet-5-5_v3.0 [more runs...] \
        --corpus CORPUS.csv --out ../ns4kge-kg/kg/ns4kge_kg.ttl

The same configuration extracted by several runs becomes one node with several
prov:wasGeneratedBy (union with provenance). The report lists every rejected item
and every name missing from the normalisation tables.
"""

import argparse
import os
import json
from datetime import date
from pathlib import Path

from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import DCAT, DCTERMS, XSD

from no_facts_pipeline.core.converters import build, load_corpus
from no_facts_pipeline.core.normalize import Normalizer
from no_facts_pipeline.core.uris import KG_IRI, KG_VERSION, KGE_MODULE_IRI, ONTOLOGY_IRI, VOID

REPO = Path(__file__).resolve().parents[3]
ONTO = Path(os.getenv("NS4KGE_ONTOLOGY", REPO.parent / "ns4kge-ontology")) / "ontology"
DEFAULT_CORPUS = REPO.parents[1] / "Pipeline_Articles/corpus_final/inclus_217/inclus_217.csv"


def kg_metadata(g: Graph) -> None:
    kg = URIRef(KG_IRI)
    g.add((kg, RDF.type, VOID.Dataset))
    g.add((kg, RDF.type, DCAT.Dataset))
    g.add((kg, DCTERMS.title, Literal("NS4KGE Knowledge Graph", lang="en")))
    g.add((kg, DCTERMS.description, Literal(
        "Experimental configurations reported in scientific articles on negative sampling "
        "for knowledge graph embeddings, extracted by an LLM pipeline, with PROV-O provenance.",
        lang="en")))
    g.add((kg, DCTERMS.license, URIRef("https://creativecommons.org/licenses/by/4.0/")))
    g.add((kg, DCTERMS.conformsTo, URIRef(ONTOLOGY_IRI)))
    g.add((kg, DCTERMS.conformsTo, URIRef(KGE_MODULE_IRI)))
    g.add((kg, DCTERMS.hasVersion, Literal(KG_VERSION)))
    g.add((kg, DCTERMS.modified, Literal(date.today().isoformat(), datatype=XSD.date)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    p.add_argument("--vocab", default=str(ONTO / "ns4kge-kge-vocab.ttl"))
    p.add_argument("--aliases", default=str(REPO / "normalization" / "aliases.json"))
    p.add_argument("--out", default="../ns4kge-kg/kg/ns4kge_kg.ttl")
    p.add_argument("--report", default=None, help="default: <out>.report.json")
    p.add_argument("--no-vocab", action="store_true", help="do not merge the SKOS vocabulary")
    args = p.parse_args()

    normalizer = Normalizer(args.vocab, args.aliases)
    g, report = build([Path(r) for r in args.runs], normalizer, load_corpus(args.corpus))
    kg_metadata(g)
    if not args.no_vocab:
        g.parse(args.vocab)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(out, format="turtle")
    rep = Path(args.report or f"{out}.report.json")
    rep.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"KG: {out} ({len(g)} triples)")
    print("Counts:", json.dumps(report["counts"], indent=1))
    print("Unknown names:", {k: len(v) for k, v in report["unknown_names"].items()})
    print(f"Report: {rep}")


if __name__ == "__main__":
    main()
