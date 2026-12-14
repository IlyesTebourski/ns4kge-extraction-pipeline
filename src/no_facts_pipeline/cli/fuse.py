"""Final NS4KGE V3 KG from three runs, the text check and the LLM judge.

Rules (decided 2026-12-14, see runs/_validation/protocole_juge.md):
- configurations: every row whose normalised key the judge confirmed, from any run;
  contradicted and unverifiable rows are dropped; no top-3 selection;
- body items (proposed / mentioned components, optimizers, losses, hardware, code
  repositories): items of any run confirmed in the article text (text check, right type);
  the role (proposed or mentioned) is the first run's (Opus) when it has the item, else the
  role all other runs agree on, else "mentioned";
- numeric training settings: first run only (not checkable);
- isVariantOf: a component whose name is a known component plus a prefix or suffix
  (TransE-FT, Pretrain-RotatE) points to it.

Each run is copied with only its kept items (runs/_kg/runs/<run>/), the copies are converted
with the usual builder (union with provenance), then variants, statistics and the
cleaning report are added.

    nofacts-fuse RUN1 RUN2 RUN3 --text-check DIR --judge DIR [--out runs/_kg]
"""

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import RDF, Literal, URIRef

from no_facts_pipeline.cli.build_kg import DEFAULT_CORPUS, kg_metadata
from no_facts_pipeline.cli.check_text import Checker, url_key
from no_facts_pipeline.cli.judge import row_key
from no_facts_pipeline.cli.report import ONTO
from no_facts_pipeline.cli.validate import run_validation
from no_facts_pipeline.core.converters import build, load_corpus
from no_facts_pipeline.core.normalize import Normalizer
from no_facts_pipeline.core.uris import CORE, KGE, iri

REPO = Path(__file__).resolve().parents[3]
GENERIC = {"sampling", "negative-sampling", "model", "models", "method", "bilinear", "random"}
GENERIC_TAIL = {"model", "models", "method", "methods", "embedding", "embeddings", "network", "networks"}
ARCHITECTURES = {"gcn", "gat", "mlp", "cnn", "rnn", "lstm", "bert", "transformer"}   # ER-MLP, R-GAT are models
NUMERIC = ("learningRate", "epochs", "batchSize", "embeddingDimension", "nsRatio")


def supported_keys(judge_dir: Path) -> tuple[dict, Counter]:
    """art -> set of confirmed keys; and verdict counts over the union (canaries excluded)."""
    keep, counts = defaultdict(set), Counter()
    for p in sorted(judge_dir.glob("A*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if "verdicts" not in rec:
            continue
        v = {x["id"]: x for x in rec["verdicts"]}
        for l in rec["lines"]:
            if l["canary"]:
                continue
            x = v.get(l["id"])
            lab = ("supported" if not x else "unverifiable" if x.get("verdict") == "unverifiable"
                   else "misplaced" if x.get("exists") else "hallucinated")
            counts[lab] += 1
            if lab == "supported":
                keep[rec["article"]].add(tuple(l["key"]))
    return keep, counts


def confirmed_items(text_dir: Path) -> set:
    """(run, article, category, key) confirmed in the text, right type."""
    out = set()
    with open(text_dir / "items.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok" and r["how"] in ("label", "form", "window"):
                out.add((r["run"], r["article"], r["category"], r["key"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="first run = reference (roles, labels, numeric settings)")
    ap.add_argument("--text-check", required=True, help="nofacts-check-text --all-articles output")
    ap.add_argument("--judge", required=True, help="nofacts-judge output")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs]
    names = [r.name for r in runs]
    out = Path(args.out or runs[0].parent / "_kg")
    norm = Normalizer(Path(ONTO) / "ns4kge-kge-vocab.ttl", REPO / "normalization" / "aliases.json")
    # the judge keys were computed with the normalisation of that day (aliases frozen next to its verdicts)
    frozen = Path(args.judge) / "aliases_at_judge.json"
    judged = Normalizer(Path(ONTO) / "ns4kge-kge-vocab.ttl",
                        frozen if frozen.exists() else REPO / "normalization" / "aliases.json", legacy=True)
    ck = Checker(norm)
    tasks = {s: lab for s, lab in norm.labels["task"].values()}
    keep, verdicts = supported_keys(Path(args.judge))
    ok_text = confirmed_items(Path(args.text_check))
    clean = Counter()                                    # cleaning report (raw rows / items)

    # roles: reference run first, then agreement of the others, else "mentioned"
    roles = defaultdict(dict)                            # (art, kind) -> key -> set of roles per run
    for run in runs:
        for f in run.glob("A*/body.json"):
            b = json.loads(f.read_text(encoding="utf-8"))
            a = f.parent.name
            for kind, cat in (("NS", "ns-body"), ("KGE", "kge-body")):
                for role in ("proposed", "mentioned"):
                    for raw in b.get(f"{role}{kind}{'Methods' if kind == 'NS' else 'Models'}") or []:
                        k, st = ck.normalise(cat, raw)
                        if st == "ok":
                            roles[(a, kind)].setdefault(k, {}).setdefault(run.name, set()).add(role)

    def final_role(a, kind, key):
        r = roles[(a, kind)].get(key, {})
        if names[0] in r:
            return "proposed" if "proposed" in r[names[0]] else "mentioned"
        allr = [("proposed" if "proposed" in v else "mentioned") for v in r.values()]
        return allr[0] if allr and len(set(allr)) == 1 else "mentioned"

    copies = out / "runs"
    if copies.exists():
        shutil.rmtree(copies)
    for run in runs:
        dst = copies / run.name
        dst.mkdir(parents=True)
        for meta in ("run.json", "log.jsonl"):
            if (run / meta).exists():
                shutil.copy(run / meta, dst / meta)
        ref = run.name == names[0]
        for art_dir in sorted(p for p in run.iterdir() if p.is_dir() and p.name.startswith("A")):
            a = art_dir.name
            (dst / a).mkdir()
            # tables: judge-confirmed rows only
            if (art_dir / "tables.json").exists():
                t = json.loads((art_dir / "tables.json").read_text(encoding="utf-8"))
                kept = []
                for c in t.get("Configurations") or []:
                    rk = row_key(c, judged, tasks)
                    if rk is None:
                        clean["rows: rejected by normalisation"] += 1
                    elif rk[0] in keep.get(a, set()):
                        kept.append(c)
                        clean["rows: kept"] += 1
                    else:
                        clean["rows: not confirmed by the judge"] += 1
                t["Configurations"] = kept
                (dst / a / "tables.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
            # body: text-confirmed items, arbitrated roles, numeric settings of the reference run
            if (art_dir / "body.json").exists():
                b = json.loads((art_dir / "body.json").read_text(encoding="utf-8"))
                for kind, cat, suffix in (("NS", "ns-body", "Methods"), ("KGE", "kge-body", "Models")):
                    lists = {"proposed": [], "mentioned": []}
                    for role in ("proposed", "mentioned"):
                        for raw in b.get(f"{role}{kind}{suffix}") or []:
                            k, st = ck.normalise(cat, raw)
                            if (run.name, a, cat, k) in ok_text:
                                lists[final_role(a, kind, k)].append(raw)
                                clean[f"{cat}: kept"] += 1
                            else:
                                clean[f"{cat}: dropped ({st if st != 'ok' else 'not found'})"] += 1
                    b[f"proposed{kind}{suffix}"] = lists["proposed"]
                    b[f"mentioned{kind}{suffix}"] = lists["mentioned"]
                ts = b.get("trainingSettings") or {}
                for field, cat in (("optimizers", "optimizer"), ("lossFunctions", "loss"), ("hardware", "hardware")):
                    vals = []
                    for raw in ts.get(field) or []:
                        k, _ = ck.normalise(cat, raw)
                        if (run.name, a, cat, k) in ok_text:
                            vals.append(raw)
                            clean[f"{cat}: kept"] += 1
                        else:
                            clean[f"{cat}: dropped (not found)"] += 1
                    ts[field] = vals
                if not ref:
                    for field in NUMERIC:
                        ts[field] = []
                b["trainingSettings"] = ts
                repos = []
                for r in b.get("codeRepositories") or []:
                    url = r.get("url", "") if isinstance(r, dict) else str(r)
                    if (run.name, a, "code", url_key(url)) in ok_text:
                        repos.append(r)
                        clean["code: kept"] += 1
                    else:
                        clean["code: dropped (not found)"] += 1
                b["codeRepositories"] = repos
                (dst / a / "body.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf-8")

    # build (union with provenance), no top-3 selection
    g, report = build([copies / n for n in names], norm, load_corpus(args.corpus), select=False)

    # isVariantOf:
    # - <known component>-<qualifier> (TransE-FT, RotatE+TransH, TANS + Freq), known = with a
    #   family / category or in two articles or more;
    # - <method>-<component with a family> (LiftNet-TransE, NoiGAN-TransE, Op-TransR): a model
    #   combined with a method is a variant of that model. The base must have a family here:
    #   a bare suffix rule linked "Bernoulli negative sampling" to "sampling".
    variants = Counter()
    for cls, kind in ((KGE.KGEModel, "kge-model"), (KGE.NSMethod, "ns-method")):
        nodes = set(g.subjects(RDF.type, cls))
        slugs = {str(n).rsplit("/", 1)[1]: n for n in nodes}
        n_arts = {s: len(set(g.subjects(CORE.proposesComponent, n)) | set(g.subjects(CORE.mentionsComponent, n))
                         | set(g.subjects(CORE.evaluatesComponent, n))) for s, n in slugs.items()}
        fam = {s for s, n in slugs.items() if (n, CORE.hasFamily, None) in g}
        known = sorted((s for s in slugs if len(s) >= 3 and s not in GENERIC and (s in fam or n_arts[s] >= 2)),
                       key=len, reverse=True)
        with_family = [s for s in known if s in fam]
        def prefix_ok(s, b_):        # "Simple Model" is not a variant of SimplE
            return s.startswith(b_ + "-") and s[len(b_) + 1:] not in GENERIC_TAIL

        def suffix_ok(s, b_):        # one-word bases only, not architectures, not "self-<base>"
            return ("-" not in b_ and b_ not in ARCHITECTURES and s.endswith("-" + b_)
                    and s != "self-" + b_)
        for s, node in slugs.items():
            base = next((b_ for b_ in known if b_ != s and prefix_ok(s, b_)), None) \
                or next((b_ for b_ in with_family if b_ != s and suffix_ok(s, b_)), None)
            if base:
                g.add((node, CORE.isVariantOf, slugs[base]))
                variants[kind] += 1
    kg_metadata(g)
    g.parse(Path(ONTO) / "ns4kge-kge-vocab.ttl")
    out.mkdir(parents=True, exist_ok=True)
    kg = out / "ns4kge_kg_v3.ttl"
    g.serialize(kg, format="turtle")
    conforms = run_validation(kg, report=out / "shacl_report.ttl")

    # statistics
    st = {}
    for cls, kind in ((KGE.KGEModel, "kge"), (KGE.NSMethod, "ns")):
        nodes = set(g.subjects(RDF.type, cls))
        arts = {n: set(g.subjects(CORE.proposesComponent, n)) | set(g.subjects(CORE.mentionsComponent, n))
                | set(g.subjects(CORE.evaluatesComponent, n)) for n in nodes}
        var = {n for n in nodes if (n, CORE.isVariantOf, None) in g}
        fam = {n for n in nodes if (n, CORE.hasFamily, None) in g}
        st[kind] = {"distinct": len(nodes), "variants": len(var), "base": len(nodes) - len(var),
                    "single_article": sum(len(v) == 1 for v in arts.values()),
                    "in_2_or_more_articles": sum(len(v) >= 2 for v in arts.values()),
                    "with_family": len(fam),
                    "evaluated": sum(bool(set(g.subjects(CORE.evaluatesComponent, n))) for n in nodes),
                    "proposed": sum(bool(set(g.subjects(CORE.proposesComponent, n))) for n in nodes)}
        fams = Counter(str(f).rsplit("/", 1)[1] for n in nodes for f in g.objects(n, CORE.hasFamily))
        st[kind]["families"] = dict(fams.most_common())
    confs = set(g.subjects(RDF.type, CORE.Configuration))
    by_runs = Counter(len(set(g.objects(c, URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")))) for c in confs)
    st["configurations"] = {"total": len(confs), "by_number_of_runs": dict(sorted(by_runs.items())),
                            "articles_with_configurations": len({a for a in g.subjects(CORE.hasConfiguration, None)})}
    st["datasets"] = len(set(g.subjects(RDF.type, KGE.KGDataset)))
    st["articles"] = len(set(g.subjects(RDF.type, CORE.Article)))
    st["triples"] = len(g)
    st["shacl_conforms"] = conforms
    st["judge_verdicts_on_union"] = dict(verdicts)
    st["cleaning"] = dict(sorted(clean.items()))
    st["variants"] = dict(variants)
    st["builder_counts"] = report["counts"]
    (out / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in st.items() if k != "builder_counts"}, indent=1, ensure_ascii=False))
    print(f"KG: {kg} ({len(g)} triples), SHACL conforms: {conforms}")


if __name__ == "__main__":
    main()
