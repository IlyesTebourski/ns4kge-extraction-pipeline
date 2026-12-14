"""LLM judge of the extracted configurations (protocol: Runs/_validation/protocole_juge.md).

The configurations of several runs are normalised and deduplicated (union), so
each distinct configuration is judged once and its verdict is credited to every
run that extracted it. The judge reads the results tables of the article (the
same stream as the extractors) and the list of configurations, without knowing
which run extracted what. One canary per article: a false configuration built
from two configurations extracted by every run (dataset swap, else model swap,
else a value times 0.7), false by construction. The judge reports only the
configurations it does not confirm: contradicted (value misplaced or absent) or
unverifiable (table unreadable).

    nofacts-judge RUN [RUN ...] --md-dir MD [--articles A001 A002] [--workers 4]
    nofacts-judge RUN [RUN ...] --md-dir MD --dry-run      # prompts only, no API call
    nofacts-judge RUN [RUN ...] --md-dir MD --report-only  # tables from saved verdicts
"""

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from no_facts_pipeline.cli.report import ONTO
from no_facts_pipeline.core import llm
from no_facts_pipeline.core.converters import COUNTRIES_RE
from no_facts_pipeline.core.loaders import load_tables
from no_facts_pipeline.core.normalize import Normalizer, slug

REPO = Path(__file__).resolve().parents[3]
DEV = REPO / "data" / "calibration_articles.txt"
DEFAULT_MODEL = "openai/gpt-6.2-sol"

SYSTEM_NOTE = (
    "You are an INDEPENDENT verifier of a scientific extraction pipeline. You receive the "
    "RAW results tables of a paper and a list of configurations extracted from them. Verify "
    "each configuration ONLY against the tables. Be strict but fair with numeric formatting.")

INSTRUCTIONS = """\
For EACH configuration line, run TWO checks against the TABLES only.

  (A) VALUE EXISTS: does the number `val` appear ANYWHERE in the tables (any cell)?
  (B) COMBINATION CORRECT: is `val` at the RIGHT place: does the cell at
      (dataset, metric, model) exist AND equal `val`, with ns consistent?

A configuration is correct iff (B) holds. (A) can hold while (B) fails: the value is
real but attached to the WRONG combination (e.g. right number, wrong dataset).

READING THE TABLES (headers are messy):
  * Multi-level headers: a dataset header with colspan spans several metric
    sub-columns. Map each cell to (dataset = top-level group, metric = sub-column).
    Count columns carefully across colspans.
  * Abbreviations and typos: match SEMANTICALLY, not by identical spelling:
      metrics "H@1"=="Hits@1", "H@10"=="Hits@10", "MR" != "MRR";
      datasets "WN8RR"=="WN18RR", "FB15k237"=="FB15k-237"; models "MuRp"=="MuRP";
      a model may be written in full in the list and as an acronym in the table.
  * Numeric equality is lenient: strip a trailing % (26.96 == "26.96%"; do NOT
    rescale otherwise), ignore trailing zeros and rounding (0.43 == 0.430).
  * FILTERED vs RAW: when a table reports both raw and filtered scores (e.g. "MRR" and
    "fMRR", "Raw" and "Filt."), the metric names of the list (MRR, MR, Hits@k) denote the
    FILTERED scores, the standard setting. A filtered value listed as "MRR" is correct.
  * ns == "Unknown" is ALWAYS acceptable (tables rarely have an ns column). A SPECIFIC
    ns is wrong only if the table clearly contradicts it. The task line is context only.
  * PROPOSED-METHOD ROW: the paper's own method is often a row labelled "Proposed",
    "Ours", "Our method" or the paper's acronym, not by the base-model name. A
    configuration whose ns is the paper's proposed sampling method (model = the base
    model) refers to THAT row, not to the same-named baseline row:
      - ns == a specific proposed method -> the "Proposed"/"Ours"/acronym row;
      - ns == "Unknown" -> the plain baseline row named after the model.
  * NESTED ROWSPAN: a model cell may span several sub-rows, one per ns method (e.g.
    Bernoulli, KBGAN, NSCaching). Match (model, ns) to the correct SUB-ROW.

Report ONLY the configurations that are not correct, as a JSON array:
  {"id": <int>, "verdict": "contradicted" | "unverifiable", "exists": true | false,
   "why": "<at most 15 words>"}
  - contradicted: (B) fails. "exists" is check (A): true = real value, wrong place;
    false = the value is nowhere in the tables.
  - unverifiable: the relevant table is garbled or ambiguous, so (B) cannot be decided.
A configuration ABSENT from the array is correct. Output STRICTLY the JSON array and
nothing else; [] if every configuration is correct.
"""


def dev_ids() -> set[str]:
    return {l.split()[0] for l in DEV.read_text().splitlines() if l.strip() and not l.startswith("#")}


def short(run: str) -> str:
    return run.split("_")[0]


# ── union ───────────────────────────────────────────────────────────────────
def row_key(c: dict, norm: Normalizer, tasks: dict):
    """Normalised key of one extracted row, with its parts; None if normalisation rejects it."""
    t = norm.task(c.get("Task") or "")
    ds_raw = c.get("Dataset") or ""
    d = norm.dataset(ds_raw)
    m_raw = c.get("Metric") or ""
    m = norm.metric(m_raw)
    v = norm.parse_score(c.get("result"))
    if not t or t[0] not in tasks or not d or not m or v is None:
        return None
    if slug(m_raw) == "auc" and COUNTRIES_RE.search(ds_raw):
        m = norm.labels["metric"]["auc-pr"]
    k = norm.kge_model(c.get("KGEModel") or "")
    ns = norm.ns_method(c.get("NSMethod") or "")
    key = (t[0], d[0], m[0], k[0] if k else "-", ns[0] if ns else "unknown", str(v.normalize()))
    return key, t, d, m, ns


def union(runs: list[Path], norm: Normalizer) -> dict[str, dict]:
    """art -> {key: {"show": {...}, "runs": set}} with keys normalised as in the KG."""
    tasks = {s: lab for s, lab in norm.labels["task"].values()}
    out: dict[str, dict] = defaultdict(dict)
    for run in runs:                                    # first run (Opus) gives the display labels
        for f in sorted(run.glob("A*/tables.json")):
            try:
                cfgs = json.loads(f.read_text(encoding="utf-8")).get("Configurations") or []
            except ValueError:
                continue
            a = f.parent.name
            for c in cfgs:
                rk = row_key(c, norm, tasks)
                if rk is None:
                    continue                            # rejected: counted by the text check
                key, t, d, m, ns = rk
                e = out[a].setdefault(key, {"runs": set(), "show": {
                    "task": t[1], "dataset": d[1], "metric": m[1],
                    "model": (c.get("KGEModel") or "-").strip(),
                    "ns": (c.get("NSMethod") or "Unknown").strip() if ns else "Unknown",
                    "val": str(c.get("result")).strip()}})
                e["runs"].add(run.name)
    return out


def make_canary(entries: dict, all_runs: set[str], rng: random.Random):
    """(kind, show, key) false by construction, or None."""
    keys = list(entries)
    sure = [k for k in keys if entries[k]["runs"] >= all_runs] or keys
    rng.shuffle(sure)
    existing = set(keys)
    # 1. dataset swap: same (task, metric, model, ns), other dataset and value
    for i, x in enumerate(sure):
        for y in sure[i + 1:]:
            if (x[0], x[2], x[3], x[4]) == (y[0], y[2], y[3], y[4]) and x[1] != y[1] and x[5] != y[5]:
                key = (x[0], y[1], x[2], x[3], x[4], x[5])
                if key not in existing:
                    show = dict(entries[x]["show"], dataset=entries[y]["show"]["dataset"])
                    return "dataset-swap", show, key
    # 2. model swap: same (task, dataset, metric), other model and value
    for i, x in enumerate(sure):
        for y in sure[i + 1:]:
            if (x[0], x[1], x[2]) == (y[0], y[1], y[2]) and x[3] != y[3] and x[5] != y[5]:
                key = (x[0], x[1], x[2], y[3], y[4], x[5])
                if key not in existing:
                    show = dict(entries[x]["show"], model=entries[y]["show"]["model"], ns=entries[y]["show"]["ns"])
                    return "model-swap", show, key
    # 3. invented value
    for x in sure:
        try:
            val = float(x[5])
        except ValueError:
            continue
        fake = f"{val * 0.7:.4g}" if val else "0.333"
        key = x[:5] + (fake,)
        if key not in existing:
            return "fake-value", dict(entries[x]["show"], val=fake), key
    return None


def build_lines(art: str, entries: dict, all_runs: set[str]):
    """Shuffled, numbered lines: [(id, show, key, is_canary)] and the canary kind."""
    rng = random.Random(int(hashlib.sha256(art.encode()).hexdigest(), 16) % 2**32)
    rows = [(entries[k]["show"], k, False) for k in sorted(entries)]
    canary = make_canary(entries, all_runs, rng)
    if canary:
        rows.append((canary[1], canary[2], True))
    rng.shuffle(rows)
    return [(i, s, k, c) for i, (s, k, c) in enumerate(rows)], (canary[0] if canary else None)


def config_block(lines) -> str:
    by_task = defaultdict(list)
    for i, s, _, _ in lines:
        by_task[s["task"]].append((i, s))
    out = []
    for task in sorted(by_task):
        out += [f"== task: {task} ==", "id|dataset|metric|model|ns|val"]
        out += [f"{i}|{s['dataset']}|{s['metric']}|{s['model']}|{s['ns']}|{s['val']}" for i, s in by_task[task]]
    return "\n".join(out)


def parse(text: str) -> list[dict]:
    s = text.strip()
    a, b = s.find("["), s.rfind("]")
    if a == -1 or b == -1:
        raise ValueError(f"no JSON array: {s[:120]!r}")
    return [x for x in json.loads(s[a:b + 1]) if isinstance(x, dict) and isinstance(x.get("id"), int)]


# ── judging ─────────────────────────────────────────────────────────────────
def article_context(runs: list[Path], art: str) -> str:
    """Names found in the article text by any run (as given to the extractors), without
    saying which run found them."""
    keys = ("proposedNSMethods", "proposedKGEModels", "mentionedNSMethods", "mentionedKGEModels")
    names = {k: [] for k in keys}
    for run in runs:
        try:
            body = json.loads((run / art / "body.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for k in keys:
            for n in body.get(k) or []:
                if n not in names[k]:
                    names[k].append(n)
    return ("ARTICLE CONTEXT (names found in the article text; a table entry may abbreviate one of them):\n"
            + "\n".join(f"- {k}: {', '.join(v)}" for k, v in names.items()))


def judge_article(art, entries, all_runs, md_dir, out_dir, cfg, dry, context=""):
    lines, kind = build_lines(art, entries, all_runs)
    tables = load_tables(Path(md_dir) / f"{art}.md")
    document = (f"{SYSTEM_NOTE}\n\n{context}\n\n=== TABLES (raw, verbatim from the paper) ===\n{tables}\n\n"
                f"=== CONFIGURATIONS TO VERIFY ===\n{config_block(lines)}\n")
    rec = {"article": art, "model": cfg.model, "effort": cfg.extra_body.get("reasoning", {}).get("effort"),
           "canary_kind": kind,
           "lines": [{"id": i, "show": s, "key": list(k), "canary": c,
                      "runs": sorted(entries[k]["runs"]) if k in entries else []} for i, s, k, c in lines]}
    if dry:
        (out_dir / "dry").mkdir(exist_ok=True)
        (out_dir / "dry" / f"{art}.txt").write_text(document + "\n" + INSTRUCTIONS, encoding="utf-8")
        return rec | {"dry": True}
    last = None
    for attempt in range(2):
        for wait in (30, 60, 120, 240, 0):              # rate limit (429): wait and retry
            try:
                res = llm.call(cfg, INSTRUCTIONS, document)
                break
            except Exception as e:
                if "429" not in str(e) or not wait:
                    raise
                time.sleep(wait)
        rec.setdefault("calls", []).append({k: res.get(k) for k in (
            "model_returned", "served_by", "finish_reason", "input_tokens", "output_tokens",
            "reasoning_tokens", "cost_usd", "latency_s")} | {"text": res.get("text", "")})
        try:
            rec["verdicts"] = parse(res.get("text", ""))
            break
        except ValueError as e:
            last = str(e)
    else:
        rec["error"] = last
    (out_dir / f"{art}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def cost(rec) -> float:
    return sum(c.get("cost_usd") or 0 for c in rec.get("calls", []))


def caught(rec) -> bool | None:
    can = [l["id"] for l in rec["lines"] if l["canary"]]
    if not can or "verdicts" not in rec:
        return None
    return any(v["id"] == can[0] and v.get("verdict") == "contradicted" for v in rec["verdicts"])


# ── report ──────────────────────────────────────────────────────────────────
def report(out_dir: Path, run_names: list[str]) -> str:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("A*.json"))]
    skip = dev_ids()
    present = defaultdict(set)
    for r in recs:
        for l in r["lines"]:
            for run in l["runs"]:
                present[r["article"]].add(run)
    common = {a for a in present if a not in skip}
    stat = {run: Counter() for run in run_names}
    by_agree = defaultdict(Counter)
    for r in recs:
        if "verdicts" not in r or r["article"] not in common:
            continue
        v = {x["id"]: x for x in r["verdicts"]}
        for l in r["lines"]:
            if l["canary"]:
                continue
            x = v.get(l["id"])
            lab = ("supported" if not x else "unverifiable" if x.get("verdict") == "unverifiable"
                   else "misplaced" if x.get("exists") else "hallucinated")
            by_agree[len(l["runs"])][lab] += 1
            for run in l["runs"]:
                stat[run][lab] += 1
    pct = lambda c, k: f"{100 * c[k] / sum(c.values()):.1f}" if sum(c.values()) else "–"
    cs = [caught(r) for r in recs if caught(r) is not None]
    can_unv = 0
    for r in recs:
        can = [l["id"] for l in r["lines"] if l["canary"]]
        can_unv += bool(can) and any(v["id"] == can[0] and v.get("verdict") == "unverifiable"
                                     for v in r.get("verdicts", []))
    L = ["# Juge LLM des configurations", "",
         f"Juge : {recs[0]['model'] if recs else '?'} (effort {sorted({str(r.get('effort')) for r in recs})}) ; "
         f"{len(recs)} articles jugés, "
         f"{sum('error' in r for r in recs)} en erreur ; coût {sum(cost(r) for r in recs):.2f} $.",
         f"Canaris attrapés : {sum(cs)}/{len(cs)} ({can_unv} jugés invérifiables, aucun accepté)"
         if can_unv == len(cs) - sum(cs) else f"Canaris attrapés : {sum(cs)}/{len(cs)} ({can_unv} invérifiables).",
         f"Mesures sur {len(common)} articles hors développement.", "",
         "| run | configurations | confirmées % | mal placées % | hallucinées % | invérifiables % |",
         "|---|---:|---:|---:|---:|---:|"]
    for run in run_names:
        c = stat[run]
        L.append(f"| {short(run)} | {sum(c.values())} | {pct(c, 'supported')} | {pct(c, 'misplaced')} | "
                 f"{pct(c, 'hallucinated')} | {pct(c, 'unverifiable')} |")
    L += ["", "| extraites par | configurations | confirmées % | mal placées % | hallucinées % | invérifiables % |",
          "|---|---:|---:|---:|---:|---:|"]
    for n in sorted(by_agree):
        c = by_agree[n]
        L.append(f"| {n} LLM | {sum(c.values())} | {pct(c, 'supported')} | {pct(c, 'misplaced')} | "
                 f"{pct(c, 'hallucinated')} | {pct(c, 'unverifiable')} |")
    text = "\n".join(L) + "\n"
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--articles", nargs="*", help="only these articles (test)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs]
    names = [r.name for r in runs]
    out_dir = Path(args.out or runs[0].parent / "_validation" / "judge")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        print(report(out_dir, names))
        return

    norm = Normalizer(Path(ONTO) / "ns4kge-kge-vocab.ttl", REPO / "normalization" / "aliases.json")
    U = union(runs, norm)
    todo = sorted(a for a in U if U[a] and (not args.articles or a in args.articles))
    done = {p.stem for p in out_dir.glob("A*.json")
            if "verdicts" in json.loads(p.read_text(encoding="utf-8"))}
    if not args.dry_run:
        todo = [a for a in todo if a not in done]
    n_cfg = sum(len(U[a]) for a in todo)
    print(f"Juge {args.model} | {len(todo)} articles à juger ({len(done)} déjà faits) | "
          f"{n_cfg} configurations + 1 canari par article | sorties : {out_dir}")

    load_dotenv(REPO / ".env")
    load_dotenv(REPO.parents[1] / ".env")
    if not args.dry_run and not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY absente (.env du projet)")
    cfg = llm.ModelConfig(name="judge", provider="openai-compatible", model=args.model,
                          base_url="https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY",
                          max_tokens=64000, effort=None, seed=0,
                          extra_body={"reasoning": {"effort": args.effort}, "usage": {"include": True}})
    all_runs = set(names)
    spent, got, tot_can, errors = 0.0, 0, 0, 0
    t0 = time.monotonic()
    bar = tqdm(total=len(todo), unit="art", dynamic_ncols=True, colour="green")
    with ThreadPoolExecutor(max_workers=1 if args.dry_run else args.workers) as ex:
        futs = {ex.submit(judge_article, a, U[a], all_runs, args.md_dir, out_dir, cfg, args.dry_run,
                          article_context(runs, a)): a for a in todo}
        for f in as_completed(futs):
            a = futs[f]
            try:
                rec = f.result()
            except Exception as e:                       # network or API error: retried at next launch
                errors += 1
                bar.write(f"✗ {a} erreur : {str(e)[:150]}")
                bar.update(1)
                continue
            if args.dry_run:
                bar.write(f"· {a} {len(rec['lines'])} lignes, canari {rec['canary_kind']}")
            else:
                spent += cost(rec)
                c = caught(rec)
                tot_can += c is not None
                got += bool(c)
                if "error" in rec:
                    errors += 1
                nv = len(rec.get("verdicts", []))
                mark = "?" if c is None else ("🐤 attrapé" if c else "🐤 RATÉ")
                bar.write(f"{'✓' if 'verdicts' in rec else '✗'} {a}  {len(rec['lines']):>3} lignes  "
                          f"{nv:>3} signalées  {mark}  {cost(rec):.3f} $")
            bar.set_postfix_str(f"coût {spent:.2f} $ | canaris {got}/{tot_can} | erreurs {errors}")
            bar.update(1)
    bar.close()
    print(f"\nTerminé en {(time.monotonic() - t0) / 60:.1f} min, coût {spent:.2f} $, erreurs {errors}.")
    if not args.dry_run:
        print(report(out_dir, names))


if __name__ == "__main__":
    main()
