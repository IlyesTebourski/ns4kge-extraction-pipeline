"""Deterministic report on one or several extraction runs. No LLM call.

    nofacts-report RUN_DIR [RUN_DIR ...] [--md-dir MD_DIR] [--gold GOLD_DIR] [--out DIR]

For every run: progress, time, tokens, cost (and projection to the corpus),
JSON validity and schema compliance, grounding of every extracted item in the
article (the hallucination proxy of the guide), conversion to the KG
(rejections, selection, unknown names) and tables with results but no
extraction. With several runs: agreement between models on the KG they produce
(3/3, 2/3, 1/3), support by the other models and relative recall against the
consensus. With --gold (same JSON format as a run: GOLD_DIR/<ARTICLE>/body.json,
tables.json): precision, recall and F1 against it.

Files written to --out (default: RUN_DIR/_report, or <runs>/_compare/<ids>):
    report.md      what to read
    report.json    every number
    articles.csv   one line per (run, article): status, time, tokens, cost, counts
    to_check.csv   every item not grounded in the article, to check by hand
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from rdflib import RDF, URIRef

from no_facts_pipeline.cli.build_kg import DEFAULT_CORPUS, ONTO, REPO
from no_facts_pipeline.core.converters import KGBuilder, load_corpus
from no_facts_pipeline.core.loaders import (chart_tables, extract_tables, is_chart,
                                            load_body_stream, not_results_reason)
from no_facts_pipeline.core.normalize import Normalizer
from no_facts_pipeline.core.uris import CORE, KGE

DEFAULT_MD = REPO.parents[1] / "Pipeline_Articles/corpus_final/inclus_217/md"
NUM_RE = re.compile(r"\d*[.,]?\d+(?:[eE][-+]?\d+)?")
TAG_RE = re.compile(r"<[^>]+>")
METRIC_RE = re.compile(r"\b(MRR|MR|Hits?|H@\d+|Mean Rank|Accuracy|Acc|AUC|F1|MAP)\b", re.I)
NOT_RESULTS_RE = re.compile(r"ablation|statistic|hyper-?\s?param|runtime|running time|training time|"
                            r"memory|parameters? (size|count|number)|example|case study|notation",
                            re.I)
BODY_NAME_FIELDS = ("proposedNSMethods", "proposedKGEModels", "mentionedNSMethods", "mentionedKGEModels")
NUMERIC_SETTINGS = ("learningRate", "epochs", "batchSize", "embeddingDimension", "nsRatio")
TEXT_SETTINGS = ("optimizers", "lossFunctions", "hardware")


def norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def numbers(text: str) -> set:
    out = set()
    for tok in NUM_RE.findall(text):
        v = Normalizer.parse_score(tok)
        if v is not None:
            out.add(v.normalize())
    return out


def pct(a, b) -> str:
    return f"{100 * a / b:.1f} %" if b else "–"


# ── one article: grounding of the outputs in the .md ─────────────────────────
class Article:
    """What the model was given, kept for the checks."""

    def __init__(self, md: Path):
        self.md = md.read_text(encoding="utf-8", errors="replace")
        self.md_norm, self.md_lower = norm(self.md), self.md.lower()
        body = load_body_stream(md)
        self.body_norm, self.body_nums = norm(body), numbers(TAG_RE.sub(" ", body))
        tables = extract_tables(md)
        flagged = chart_tables(md)
        self.tables = [t for i, t in enumerate(tables)        # the tables sent (load_tables)
                       if not is_chart(tables, i, flagged) and not not_results_reason(t["caption"])]
        self.by_label = defaultdict(list)
        for t in self.tables:
            self.by_label[norm(t["label"])].append(t)

    def table_text(self, label) -> str | None:
        ts = self.by_label.get(norm(label))
        return None if not ts else " ".join(t["caption"] + " " + TAG_RE.sub(" ", t["html"]) for t in ts)


def check_body(a: Article, data: dict, todo: list, ctx: dict) -> Counter:
    c = Counter()
    for f in BODY_NAME_FIELDS:
        for name in data.get(f) or []:
            ok = norm(name) in a.body_norm
            c["names"] += 1
            c["names_grounded"] += ok
            if not ok:
                todo.append({**ctx, "stream": "body", "field": f, "item": name,
                             "problem": "name not found in the text sent"})
    ts = data.get("trainingSettings") or {}
    for f in NUMERIC_SETTINGS + TEXT_SETTINGS:
        for v in ts.get(f) or []:
            if f in NUMERIC_SETTINGS:
                x = Normalizer.parse_score(v)
                ok = x is not None and x.normalize() in a.body_nums
            else:
                ok = norm(v) in a.body_norm
            c["settings"] += 1
            c["settings_grounded"] += ok
            if not ok:
                todo.append({**ctx, "stream": "body", "field": f, "item": v,
                             "problem": "value not found in the text sent"})
    for r in data.get("codeRepositories") or []:
        url = (r.get("url") if isinstance(r, dict) else r) or ""
        key = re.sub(r"^https?://(www\.)?", "", url.strip().lower()).rstrip("/.")
        ok = bool(key) and key in a.md_lower
        c["repos"] += 1
        c["repos_grounded"] += ok
        if not ok:
            todo.append({**ctx, "stream": "body", "field": "codeRepositories", "item": url,
                         "problem": "URL not found in the article"})
    return c


def check_tables(a: Article, data: dict, todo: list, ctx: dict) -> tuple[Counter, list]:
    c, cited = Counter(), set()
    for cfg in data.get("Configurations") or []:
        c["configs"] += 1
        src = cfg.get("sourceTable") or ""
        text = a.table_text(src)
        item = (f"{src} | {cfg.get('KGEModel')} + {cfg.get('NSMethod')} | {cfg.get('Dataset')} | "
                f"{cfg.get('Metric')} = {cfg.get('result')}")
        problems = []
        if text is None:
            problems.append("table label not among the tables sent")
        else:
            cited.add(norm(src))
            c["table_found"] += 1
        v = Normalizer.parse_score(cfg.get("result"))
        in_table = text is not None and v is not None and v.normalize() in numbers(text)
        in_any = v is not None and any(v.normalize() in numbers(TAG_RE.sub(" ", t["html"]))
                                       for t in a.tables)
        c["value_in_cited_table"] += in_table
        c["value_in_any_table"] += in_any
        if not in_table:
            problems.append("value not in the cited table" + ("" if not in_any else " (found in another)"))
        ds = norm(cfg.get("Dataset") or "")
        ds_ok = bool(ds) and ((text is not None and ds in norm(text)) or ds in a.md_norm)
        c["dataset_grounded"] += ds_ok
        if not ds_ok:
            problems.append("dataset not found")
        for f in ("KGEModel", "NSMethod"):
            name = cfg.get(f) or ""
            if name and name.lower() != "unknown":
                c["names"] += 1
                ok = norm(name) in a.md_norm
                c["names_grounded"] += ok
                if not ok:
                    problems.append(f"{f} not found literally in the article")
        if problems:
            todo.append({**ctx, "stream": "tables", "field": "Configuration", "item": item,
                         "problem": "; ".join(problems)})
    uncited = [t["label"] for t in a.tables
               if norm(t["label"]) not in cited and not NOT_RESULTS_RE.search(t["caption"])
               and METRIC_RE.search(TAG_RE.sub(" ", t["html"][:1500]))]
    return c, uncited


# ── one run ──────────────────────────────────────────────────────────────────
def kg_items(g) -> dict[str, dict[str, set]]:
    """Per article: the items of the KG produced by a run, as comparable tuples."""
    out = defaultdict(lambda: defaultdict(set))
    s = lambda x: str(x).rsplit("/id/", 1)[-1] if x is not None else ""
    for art, cfg in g.subject_objects(CORE.hasConfiguration):
        a = s(art).split("/")[-1].upper()
        one = lambda p: g.value(cfg, p)
        out[a]["configurations"].add((s(one(KGE.hasKGEModel)), s(one(KGE.hasNSMethod)), s(one(CORE.hasTask)),
                                      s(one(CORE.hasDataset)), s(one(CORE.hasMetric)),
                                      s(one(CORE.hasEvaluationSetting)), str(one(CORE.result))))
    for kind, p in (("proposed", CORE.proposesComponent), ("mentioned", CORE.mentionsComponent),
                    ("code repositories", CORE.codeRepository), ("datasets", CORE.usesDataset)):
        for art, o in g.subject_objects(p):
            out[s(art).split("/")[-1].upper()][kind].add(s(o))
    for art, ts in g.subject_objects(CORE.hasTrainingSettings):
        for p, o in g.predicate_objects(ts):
            if p in (CORE.trainingParameter, RDF.type) or "prov" in str(p):
                continue
            out[s(art).split("/")[-1].upper()]["training settings"].add((str(p).split("#")[-1].split("/")[-1], s(o)))
    return out


def run_report(run_dir: Path, md_dir: Path, corpus: dict, vocab: Path, aliases: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    logs = [json.loads(l) for l in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] \
        if (run_dir / "log.jsonl").exists() else []
    per_art = defaultdict(Counter)
    calls = Counter()
    served, returned, stamps = Counter(), Counter(), []
    for e in logs:
        a = per_art[e["article_iri"]]
        a["calls"] += 1
        for k in ("latency_s", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd"):
            a[k] += e.get(k) or 0
        calls["calls"] += 1
        calls["api_errors"] += "error" in e
        calls["json_valid"] += bool(e.get("json_valid"))
        calls["schema_ok"] += bool(e.get("json_valid")) and not e.get("schema_errors")
        calls["complete"] += e.get("finish_reason") in ("end_turn", "stop", "stop_sequence")
        calls["truncated"] += e.get("finish_reason") in ("max_tokens", "length")
        calls["refusals"] += e.get("finish_reason") == "refusal"
        calls["cost_from_list_price"] += e.get("cost_source") == "list price"
        served[e.get("served_by") or "–"] += 1
        returned[e.get("model_returned") or "–"] += 1
        stamps.append(e["timestamp_utc"])

    rows, todo, uncited, empty = [], [], {}, []
    totals = Counter()
    articles = sorted(set(per_art) | {p.name for p in run_dir.iterdir() if p.is_dir() and not p.name.startswith("_")})
    for art in articles:
        d = run_dir / art
        st = per_art[art]
        done = (d / "body.json").exists() and (d / "tables.json").exists()
        row = {"run": meta["run_id"], "article": art, "status": "done" if done else "failed",
               "calls": st["calls"], "time_s": round(st["latency_s"], 1),
               "input_tokens": st["input_tokens"], "output_tokens": st["output_tokens"],
               "reasoning_tokens": st["reasoning_tokens"], "cost_usd": round(st["cost_usd"], 4)}
        md = md_dir / f"{art}.md"
        if done and md.exists():
            a = Article(md)
            body = json.loads((d / "body.json").read_text(encoding="utf-8"))
            tables = json.loads((d / "tables.json").read_text(encoding="utf-8"))
            ctx = {"run": meta["run_id"], "article": art}
            cb = check_body(a, body, todo, ctx)
            ct, unc = check_tables(a, tables, todo, ctx)
            uncited[art] = unc
            if ct["configs"] == 0 and unc:
                empty.append(art)              # valid JSON, but nothing although results tables exist
            for f in BODY_NAME_FIELDS:
                row[f] = len(body.get(f) or [])
            row["training_values"] = cb["settings"]
            row["repos"] = cb["repos"]
            row["configurations"] = ct["configs"]
            row["values_in_cited_table"] = pct(ct["value_in_cited_table"], ct["configs"])
            row["tables_sent"] = len(a.tables)
            row["results_tables_without_extraction"] = len(unc)
            totals.update({f"body_{k}": v for k, v in cb.items()})
            totals.update({f"tables_{k}": v for k, v in ct.items()})
            totals["uncited_tables"] += len(unc)
        rows.append(row)

    normalizer = Normalizer(vocab, aliases)
    b = KGBuilder(normalizer, corpus)
    b.add_run(run_dir)
    g = b.finish()
    done = [r for r in rows if r["status"] == "done"]
    n_corpus = len(list(md_dir.glob("*.md")))
    cost = sum(r["cost_usd"] for r in rows)
    mean = lambda k: sum(r[k] for r in done) / len(done) if done else 0
    return {
        "run_id": meta["run_id"], "model": meta["model_config"], "prompts": meta["prompts"],
        "pipeline_version": meta["pipeline_version"],
        "models_returned": dict(returned), "served_by": dict(served),
        "first_call_utc": min(stamps) if stamps else None, "last_call_utc": max(stamps) if stamps else None,
        "progress": {"articles_attempted": len(rows), "done": len(done), "failed": len(rows) - len(done),
                     "corpus_size": n_corpus},
        "calls": dict(calls),
        "usage": {"time_s": round(sum(r["time_s"] for r in rows), 1),
                  "input_tokens": sum(r["input_tokens"] for r in rows),
                  "output_tokens": sum(r["output_tokens"] for r in rows),
                  "reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
                  "cost_usd": round(cost, 4),
                  "mean_per_done_article": {k: round(mean(k), 4) for k in
                                            ("time_s", "input_tokens", "output_tokens", "cost_usd")},
                  "projection_corpus": {"cost_usd": round(mean("cost_usd") * n_corpus, 2),
                                        "sequential_time_h": round(mean("time_s") * n_corpus / 3600, 2)}},
        "grounding": dict(totals),
        "conversion": {"counts": dict(sorted(b.report.items())),
                       "rejected_by_reason": dict(Counter(r["reason"] for r in b.rejected)),
                       "unknown_names": {k: sorted(v) for k, v in normalizer.unknown.items()}},
        "uncited_results_tables": {k: v for k, v in uncited.items() if v},
        "empty_with_results_tables": empty,
        "_rows": rows, "_todo": todo, "_kg": kg_items(g), "_rejected": b.rejected,
    }


# ── several runs, gold ───────────────────────────────────────────────────────
def gold_items(gold_dir: Path, corpus: dict, vocab: Path, aliases: Path) -> dict:
    b = KGBuilder(Normalizer(vocab, aliases), corpus)
    node = URIRef("urn:ns4kge:gold")
    for d in sorted(p for p in gold_dir.iterdir() if p.is_dir()):
        for stream in ("body", "tables"):
            f = d / f"{stream}.json"
            if f.exists():
                data = json.loads(f.read_text(encoding="utf-8"))
                (b.body(d.name, "gold", data, node) if stream == "body" else b.tables(d.name, data, node))
    return kg_items(b.finish())


def compare(reports: list[dict], gold: dict | None) -> dict:
    ids = [r["run_id"] for r in reports]
    common = set.intersection(*[{x["article"] for x in r["_rows"] if x["status"] == "done"} for r in reports])
    kinds = sorted({k for r in reports for a in common for k in r["_kg"].get(a, {})})
    out = {"runs": ids, "articles_compared": sorted(common), "by_kind": {}}
    for kind in kinds:
        sets = {r["run_id"]: {(a, x) for a in common for x in r["_kg"].get(a, {}).get(kind, set())}
                for r in reports}
        union = set().union(*sets.values())
        support = Counter({x: sum(x in s for s in sets.values()) for x in union})
        consensus = {x for x, n in support.items() if n >= 2}
        per = {}
        for rid, s in sets.items():
            others = set().union(*[v for k, v in sets.items() if k != rid])
            per[rid] = {"items": len(s),
                        "supported_by_another_model": pct(len(s & others), len(s)),
                        "relative_recall_vs_consensus": pct(len(s & consensus), len(consensus))}
            if gold is not None:
                gs = {(a, x) for a in common & set(gold) for x in gold[a].get(kind, set())}
                ss = {(a, x) for (a, x) in s if a in gold}
                tp = len(gs & ss)
                p_, r_ = (tp / len(ss) if ss else 0), (tp / len(gs) if gs else 0)
                per[rid]["gold"] = {"precision": round(p_, 3), "recall": round(r_, 3),
                                    "f1": round(2 * p_ * r_ / (p_ + r_), 3) if p_ + r_ else 0.0}
        dist = Counter(support.values())
        entry = {"union": len(union),
                 "agreement": {f"{n}/{len(reports)}": dist[n] for n in range(len(reports), 0, -1)},
                 "per_run": per}
        if kind == "configurations":
            # same configuration, different score: a value error in at least one run
            keys = defaultdict(set)
            for (a, x) in union:
                keys[(a, x[:-1])].add(x[-1])
            entry["same_configuration_different_score"] = sum(len(v) > 1 for v in keys.values())
        out["by_kind"][kind] = entry
    return out


# ── output ───────────────────────────────────────────────────────────────────
def md_table(head: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def write(reports: list[dict], cmp: dict | None, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    L = [f"# Extraction report — {', '.join(r['run_id'] for r in reports)}",
         f"Generated {datetime.now().isoformat(timespec='seconds')} by `nofacts-report` (no LLM call).", ""]
    L += ["## Runs", md_table(
        ["run", "model requested", "model returned", "served by", "prompts (sha256)", "pipeline", "calls"],
        [[r["run_id"], r["model"]["model"], ", ".join(r["models_returned"]), ", ".join(r["served_by"]),
          ", ".join(f"{k} {v['sha256'][:8]}" for k, v in r["prompts"].items()), r["pipeline_version"][:12],
          f"{r['first_call_utc']} → {r['last_call_utc']}"] for r in reports]), ""]
    L += ["## Progress, time, tokens, cost", md_table(
        ["run", "done / attempted", "failed", "LLM time", "tokens in", "tokens out (reasoning)", "cost",
         "per article", "projection to corpus"],
        [[r["run_id"], f"{r['progress']['done']} / {r['progress']['articles_attempted']}", r["progress"]["failed"],
          f"{r['usage']['time_s'] / 60:.1f} min", r["usage"]["input_tokens"],
          f"{r['usage']['output_tokens']} ({r['usage']['reasoning_tokens']})", f"${r['usage']['cost_usd']:.2f}",
          f"{r['usage']['mean_per_done_article']['time_s']:.0f} s, ${r['usage']['mean_per_done_article']['cost_usd']:.3f}",
          f"${r['usage']['projection_corpus']['cost_usd']:.0f}, {r['usage']['projection_corpus']['sequential_time_h']} h "
          f"sequential ({r['progress']['corpus_size']} articles)"] for r in reports]),
          "Cost: billed cost returned by OpenRouter; list price × tokens for Anthropic.", ""]
    L += ["## Validity (per LLM call)", md_table(
        ["run", "calls", "JSON valid", "schema compliant", "complete", "truncated", "refusals", "API errors"],
        [[r["run_id"], r["calls"].get("calls", 0), pct(r["calls"].get("json_valid", 0), r["calls"].get("calls", 0)),
          pct(r["calls"].get("schema_ok", 0), r["calls"].get("calls", 0)),
          pct(r["calls"].get("complete", 0), r["calls"].get("calls", 0)), r["calls"].get("truncated", 0),
          r["calls"].get("refusals", 0), r["calls"].get("api_errors", 0)] for r in reports]), ""]
    for r in reports:
        if r["empty_with_results_tables"]:
            L += [f"**Warning — {r['run_id']}: no configuration although the article has results tables: "
                  + ", ".join(r["empty_with_results_tables"]) + "** (valid JSON, so not counted above).", ""]
    gr = lambda r, a, b: pct(r["grounding"].get(a, 0), r["grounding"].get(b, 0))
    L += ["## Grounding in the article (hallucination proxy)",
          "Share of extracted items found in what the model was given. An item not found is not "
          "necessarily wrong (an expanded acronym, a reformatted number): see `to_check.csv`.", md_table(
        ["run", "scores in the cited table", "scores in any table", "cited table exists", "dataset found",
         "table names found", "body names found", "training values found", "repositories found"],
        [[r["run_id"], gr(r, "tables_value_in_cited_table", "tables_configs"),
          gr(r, "tables_value_in_any_table", "tables_configs"), gr(r, "tables_table_found", "tables_configs"),
          gr(r, "tables_dataset_grounded", "tables_configs"), gr(r, "tables_names_grounded", "tables_names"),
          gr(r, "body_names_grounded", "body_names"), gr(r, "body_settings_grounded", "body_settings"),
          gr(r, "body_repos_grounded", "body_repos")] for r in reports]), ""]
    L += ["## Conversion to the KG"]
    for r in reports:
        c = r["conversion"]
        L += [f"**{r['run_id']}** — " + ", ".join(f"{k}: {v}" for k, v in c["counts"].items()
                                                  if not k.startswith("rejected:")),
              "", "Rejected: " + (", ".join(f"{k} ({v})" for k, v in c["rejected_by_reason"].items()) or "none"),
              "", "Unknown names (to add to `normalization/aliases.json` or check): "
              + ("; ".join(f"{k}: {', '.join(v)}" for k, v in c["unknown_names"].items()) or "none"), ""]
    L += ["## Results tables with no extraction",
          "Tables sent to the model, with a metric in their header, not an ablation/statistics/"
          "hyperparameter table by their caption, and cited by no configuration. Some are expected "
          "(top-3 selection across tables)."]
    for r in reports:
        u = r["uncited_results_tables"]
        L.append(f"- **{r['run_id']}**: " + ("; ".join(f"{a}: {', '.join(v)}" for a, v in u.items()) or "none"))
    L.append("")
    if cmp:
        L += [f"## Agreement between runs ({len(cmp['articles_compared'])} common articles)",
              "Items of the KG each run produces (after normalisation and selection). "
              "Consensus = items produced by at least 2 runs."]
        for kind, e in cmp["by_kind"].items():
            L += [f"### {kind}", "Agreement: " + ", ".join(f"{k}: {v}" for k, v in e["agreement"].items())
                  + f" (union {e['union']})"
                  + (f"; same configuration with different scores: {e['same_configuration_different_score']}"
                     if "same_configuration_different_score" in e else ""), ""]
            head = ["run", "items", "supported by another run", "relative recall vs consensus"]
            has_gold = any("gold" in v for v in e["per_run"].values())
            head += ["gold P", "gold R", "gold F1"] if has_gold else []
            L += [md_table(head, [[k, v["items"], v["supported_by_another_model"], v["relative_recall_vs_consensus"]]
                                  + ([v["gold"]["precision"], v["gold"]["recall"], v["gold"]["f1"]] if has_gold else [])
                                  for k, v in e["per_run"].items()]), ""]
    L += ["## Per article", md_table(
        ["run", "article", "status", "time (s)", "tokens in/out", "cost", "proposed NS / KGE",
         "mentioned NS / KGE", "training values", "configurations", "scores in cited table",
         "results tables w/o extraction"],
        [[x["run"], x["article"], x["status"], x["time_s"], f"{x['input_tokens']}/{x['output_tokens']}",
          f"${x['cost_usd']:.3f}", f"{x.get('proposedNSMethods', '–')} / {x.get('proposedKGEModels', '–')}",
          f"{x.get('mentionedNSMethods', '–')} / {x.get('mentionedKGEModels', '–')}",
          x.get("training_values", "–"), x.get("configurations", "–"), x.get("values_in_cited_table", "–"),
          x.get("results_tables_without_extraction", "–")] for r in reports for x in r["_rows"]])]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in reports]
    (out / "report.json").write_text(json.dumps({"runs": clean, "comparison": cmp}, indent=1, default=str,
                                                ensure_ascii=False), encoding="utf-8")
    rows = [x for r in reports for x in r["_rows"]]
    cols = list(dict.fromkeys(k for x in rows for k in x))
    with (out / "articles.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    todo = [x for r in reports for x in r["_todo"]] + [
        {"run": r["run_id"], "article": x.get("article", ""), "stream": "conversion", "field": x["reason"],
         "item": json.dumps({k: v for k, v in x.items() if k not in ("reason", "article")}, ensure_ascii=False,
                            default=str)[:300], "problem": "rejected when building the KG"}
        for r in reports for x in r["_rejected"]]
    with (out / "to_check.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "article", "stream", "field", "item", "problem"])
        w.writeheader()
        w.writerows(todo)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--md-dir", default=str(DEFAULT_MD))
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    p.add_argument("--vocab", default=str(ONTO / "ns4kge-kge-vocab.ttl"))
    p.add_argument("--aliases", default=str(REPO / "normalization" / "aliases.json"))
    p.add_argument("--gold", default=None, help="hand-checked outputs, same layout as a run")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    corpus = load_corpus(args.corpus)
    runs = [Path(r) for r in args.runs]
    reports = [run_report(r, Path(args.md_dir), corpus, Path(args.vocab), Path(args.aliases)) for r in runs]
    gold = gold_items(Path(args.gold), corpus, Path(args.vocab), Path(args.aliases)) if args.gold else None
    cmp = compare(reports, gold) if len(reports) > 1 or gold else None
    out = Path(args.out) if args.out else (runs[0] / "_report" if len(runs) == 1 else
                                           runs[0].parent / "_compare" / "+".join(r.name for r in runs))
    write(reports, cmp, out)
    print(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
