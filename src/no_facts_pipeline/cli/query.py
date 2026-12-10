"""Run the competency queries (queries/cq*.rq) over a NS4KGE V3 graph.

    nofacts-query --data ../ns4kge-kg/kg/ns4kge_kg.ttl [--only cq05 cq10] [--limit 15]
"""

import argparse
from pathlib import Path

from rdflib import Graph

REPO = Path(__file__).resolve().parents[3]
SHORT = [("https://w3id.org/ns4kge/id/", ""), ("https://w3id.org/ns4kge/core#", "ns4kge:"),
         ("https://w3id.org/ns4kge/kge#", "ns4kge-kge:")]


def compact(value) -> str:
    text = "" if value is None else str(value)
    for base, short in SHORT:
        text = text.replace(base, short)
    return text


def run(graph: Graph, path: Path, limit: int) -> int:
    text = path.read_text(encoding="utf-8")
    print("=" * 70)
    print(text.splitlines()[0].lstrip("# "))
    print("=" * 70)
    res = graph.query(text)
    rows = list(res)
    print("  " + " | ".join(str(v) for v in res.vars))
    for row in rows[:limit]:
        print("  " + " | ".join(compact(x) for x in row))
    if not rows:
        print("  (no results)")
    elif len(rows) > limit:
        print(f"  ... ({len(rows) - limit} more rows)")
    print()
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--queries", default=str(REPO / "queries"))
    p.add_argument("--only", nargs="*", help="query file stems, e.g. cq05 cq10")
    p.add_argument("--limit", type=int, default=15)
    args = p.parse_args()

    g = Graph().parse(args.data)
    print(f"Loaded {len(g)} triples\n")
    files = sorted(Path(args.queries).glob("cq*.rq"))
    if args.only:
        files = [f for f in files if f.stem in set(args.only)]
    for f in files:
        run(g, f, args.limit)


if __name__ == "__main__":
    main()
