"""GNN study (paper, Section 5): normalisation, text check and LLM judge on the Opus run.

Same principles as the KGE pipeline, reusing its code: names are normalised (case, hyphens,
spaces, a few aliases), a configuration needs at least one component, entities are looked up
in the article text with the KGE text-check matcher, and configurations are verified by the
same judge (GPT-6.2 Sol, high effort, seed 0) with one canary per article. Only the wording of
the judge instructions changes: GNN model / pooling method instead of KGE model / NS method.

Run from the pipeline repo, with GNN_DIR the study folder of the KG repository plus md/
(the parsed articles, not redistributed):
  GNN_DIR=../ns4kge-kg/gnn uv run python gnn/gnn_check.py            # text check + judge
  GNN_DIR=../ns4kge-kg/gnn uv run python gnn/gnn_check.py --no-judge # text check only
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from no_facts_pipeline.cli import judge as J
from no_facts_pipeline.cli.check_text import found
from no_facts_pipeline.core.loaders import load_body_stream, load_tables
import html
from no_facts_pipeline.core import llm

# Study folder (runs/, md/, validation/): next to this script, or GNN_DIR.
G = Path(os.environ.get("GNN_DIR") or Path(__file__).resolve().parent)
RUN = G / "runs" / "opus-5-5_gnn"
MD = G / "md"
OUT = G / "validation"

key = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
ALIASES = {  # compact form -> compact canonical form
    "dd": "d&d", "imdbb": "imdbbinary", "imdbm": "imdbmulti", "rdtb": "redditbinary",
    "rdtm5k": "redditmulti5k", "redditmulti12k": "redditmulti12k",
    "topkpool": "topk", "eigenpool": "eigenpooling", "hgpsl": "hierarchicalgraphpoolingwithstructurelearning",
    "asap": "adaptivestructureawarepooling", "gmt": "graphmultisettransformer",
    "graphisomorphismnetwork": "gin", "deepgraphcnn": "dgcnn", "pscn": "patchysan",
}
NONE = {"", "unknown", "none", "-", "na"}


def canon(name: str) -> str | None:
    k = key(name)
    if k in NONE:
        return None
    k = k.replace("&", "")
    return ALIASES.get(k, k)


def score(v) -> str | None:
    s = re.sub(r"[%\s]", "", str(v or ""))
    try:
        return str(Decimal(s).normalize())
    except InvalidOperation:
        return None


def load(art: str, stream: str) -> dict:
    return json.loads((RUN / art / f"{stream}.json").read_text(encoding="utf-8"))


def configurations(art: str) -> dict:
    """key -> {"runs", "show"}, deduplicated after normalisation, as the judge expects."""
    out = {}
    for c in load(art, "tables").get("Configurations") or []:
        m, p, d, v = canon(c.get("KGEModel")), canon(c.get("NSMethod")), canon(c.get("Dataset")), score(c.get("result"))
        if not (m or p) or not d or v is None:
            continue                                     # needs a component, a dataset and a score
        k = (c.get("Task") or "Graph Classification", d, key(c.get("Metric")), m or "-", p or "-", v)
        out.setdefault(k, {"runs": {RUN.name}, "show": {
            "task": k[0], "dataset": c["Dataset"], "metric": c.get("Metric"),
            "model": c["KGEModel"] if m else "-", "ns": c["NSMethod"] if p else "Unknown",
            "val": str(c["result"]).strip()}})
    return out


def text_check(arts) -> dict:
    """Precision of distinct entities per article: share found in the article text."""
    cats = defaultdict(lambda: [0, 0])                   # cat -> [found, total]
    misses = defaultdict(list)
    for a in arts:
        md = MD / f"{a}.md"                              # same streams as the KGE text check
        text = html.unescape(load_body_stream(md) + "\n" + load_tables(md))
        text = re.sub(r"</?sub>|\$", "", text)               # subscripts: SAGPool<sub>h</sub>, SAGPool$_h$
        b, t = load(a, "body"), load(a, "tables").get("Configurations") or []
        ts = b.get("trainingSettings") or {}
        ents = {
            "gnn model": [*b["proposedKGEModels"], *b["mentionedKGEModels"], *(c["KGEModel"] for c in t)],
            "pooling method": [*b["proposedNSMethods"], *b["mentionedNSMethods"], *(c["NSMethod"] for c in t)],
            "dataset": [c["Dataset"] for c in t],
            "training setting": [*ts.get("optimizers", []), *ts.get("lossFunctions", []), *ts.get("hardware", [])],
        }
        for cat, raws in ents.items():
            forms = defaultdict(set)
            for r in raws:
                if canon(r):
                    forms[canon(r)].add(r)
            for c, rs in forms.items():
                ok = any(found(r, text, "precision", cat == "dataset")
                         or ("&" in r and r in text) for r in rs)   # the matcher splits on "&" (D&D)
                cats[cat][0] += ok
                cats[cat][1] += 1
                if not ok:
                    misses[cat].append(f"{a}:{sorted(rs)[0]}")
    return {c: {"found": f, "total": n, "precision": round(100 * f / n, 1)} for c, (f, n) in cats.items()} | {
        "misses": misses}


INSTRUCTIONS = (J.INSTRUCTIONS
    .replace("(dataset, metric, model) exist AND equal `val`, with ns consistent?",
             "(dataset, metric, model) exist AND equal `val`, with pooling consistent?")
    .replace("models \"MuRp\"==\"MuRP\"", "models \"GraphSage\"==\"GraphSAGE\"")
    .replace("  * FILTERED vs RAW: when a table reports both raw and filtered scores (e.g. \"MRR\" and\n"
             "    \"fMRR\", \"Raw\" and \"Filt.\"), the metric names of the list (MRR, MR, Hits@k) denote the\n"
             "    FILTERED scores, the standard setting. A filtered value listed as \"MRR\" is correct.\n", "")
    .replace("ns == \"Unknown\" is ALWAYS acceptable (tables rarely have an ns column). A SPECIFIC\n"
             "    ns is wrong only if the table clearly contradicts it.",
             "model == \"-\" or pooling == \"Unknown\" is ALWAYS acceptable (rows often name only one\n"
             "    of them). A SPECIFIC model or pooling is wrong only if the table clearly contradicts it.")
    .replace("A\n    configuration whose ns is the paper's proposed sampling method (model = the base\n"
             "    model) refers to THAT row, not to the same-named baseline row:\n"
             "      - ns == a specific proposed method -> the \"Proposed\"/\"Ours\"/acronym row;\n"
             "      - ns == \"Unknown\" -> the plain baseline row named after the model.",
             "A\n    configuration whose pooling is the paper's proposed method refers to THAT row.")
    .replace("one per ns method (e.g.\n    Bernoulli, KBGAN, NSCaching). Match (model, ns) to the correct SUB-ROW.",
             "one per pooling method.\n    Match (model, pooling) to the correct SUB-ROW."))


def config_block(lines) -> str:
    by_task = defaultdict(list)
    for i, s, _, _ in lines:
        by_task[s["task"]].append((i, s))
    out = []
    for task in sorted(by_task):
        out += [f"== task: {task} ==", "id|dataset|metric|model|pooling|val"]
        out += [f"{i}|{s['dataset']}|{s['metric']}|{s['model']}|{s['ns']}|{s['val']}" for i, s in by_task[task]]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--max-usd", type=float, default=3.0)
    a = ap.parse_args()
    arts = sorted(p.name for p in RUN.glob("G*") if (p / "tables.json").exists())
    OUT.mkdir(exist_ok=True)
    U = {art: configurations(art) for art in arts}
    tc = text_check(arts)
    summary = {"articles": len(arts), "configurations": sum(map(len, U.values())),
               "per_article": {k: len(v) for k, v in U.items()}, "text_check": tc}
    if not a.no_judge:
        load_dotenv(find_dotenv(usecwd=True))
        J.INSTRUCTIONS, J.config_block = INSTRUCTIONS, config_block
        J.SYSTEM_NOTE = J.SYSTEM_NOTE.replace("a scientific extraction pipeline", "a scientific extraction pipeline (graph neural networks)")
        cfg = llm.ModelConfig(name="judge", provider="openai-compatible", model=J.DEFAULT_MODEL,
                              base_url="https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY",
                              max_tokens=64000, effort=None, seed=0,
                              extra_body={"reasoning": {"effort": "high"}, "usage": {"include": True}})
        spent, bad, total, can_ok, can_n, unv = 0.0, 0, 0, 0, 0, 0
        jdir = OUT / "judge"
        jdir.mkdir(exist_ok=True)
        for art in arts:
            if spent > a.max_usd:
                sys.exit(f"budget {a.max_usd} $ dépassé : arrêt")
            ctx = J.article_context([RUN], art)
            rec = J.judge_article(art, U[art], {RUN.name}, MD, jdir, cfg, False, ctx)
            spent += J.cost(rec)
            v = {x["id"]: x for x in rec.get("verdicts", [])}
            for ln in rec["lines"]:
                if ln["canary"]:
                    can_n += 1
                    can_ok += ln["id"] in v
                else:
                    total += 1
                    if ln["id"] in v:
                        bad += v[ln["id"]].get("verdict") == "contradicted"
                        unv += v[ln["id"]].get("verdict") == "unverifiable"
            print(f"{art} {len(U[art])} configs, flagged {sum(1 for l in rec['lines'] if l['id'] in v and not l['canary'])}, "
                  f"canary caught {any(l['canary'] and l['id'] in v for l in rec['lines'])}, ${spent:.3f}", flush=True)
        summary["judge"] = {"configurations": total, "contradicted": bad, "unverifiable": unv,
                            "confirmed_pct": round(100 * (total - bad - unv) / total, 1),
                            "canaries_caught": f"{can_ok}/{can_n}", "cost_usd": round(spent, 3)}
    elif (OUT / "summary.json").exists():  # --no-judge keeps the judge results of the last run
        old = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        if "judge" in old:
            summary["judge"] = old["judge"]
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_article"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
