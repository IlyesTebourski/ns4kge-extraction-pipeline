"""SHACL-validate a NS4KGE V3 graph, WITHOUT inference.

The released KG must materialise super-properties and super-classes, so this
strict mode catches a conversion that forgets them. The ontology modules are added
to the data graph so that sh:class follows rdfs:subClassOf.

    nofacts-validate --data ../ns4kge-kg/kg/ns4kge_kg.ttl
"""

import argparse
import os
import sys
from pathlib import Path

from pyshacl import validate
from rdflib import Graph

REPO = Path(__file__).resolve().parents[3]
ONTO_REPO = Path(os.getenv("NS4KGE_ONTOLOGY", REPO.parent / "ns4kge-ontology"))
MODULES = ["ns4kge-core.ttl", "ns4kge-kge.ttl", "ns4kge-kge-vocab.ttl"]
SHAPES = ["ns4kge-core-shapes.ttl", "ns4kge-kge-shapes.ttl"]


def run_validation(data: str | Path, ontology_repo: str | Path = ONTO_REPO,
                   report: str | Path | None = None) -> bool:
    onto = Path(ontology_repo)
    dg = Graph().parse(data)
    print(f"Data graph: {len(dg)} triples")
    for m in MODULES:
        dg.parse(onto / "ontology" / m)
    sg = Graph()
    for s in SHAPES:
        sg.parse(onto / "shapes" / s)
    conforms, _, text = validate(dg, shacl_graph=sg, inference="none", advanced=True)
    if report:
        Path(report).write_text(text, encoding="utf-8")
        print(f"Report: {report}")
    print(text if not conforms else "Conforms to all SHACL shapes.")
    return conforms


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--ontology-repo", default=str(ONTO_REPO))
    p.add_argument("--report", default=None)
    args = p.parse_args()
    sys.exit(0 if run_validation(args.data, args.ontology_repo, args.report) else 1)


if __name__ == "__main__":
    main()
