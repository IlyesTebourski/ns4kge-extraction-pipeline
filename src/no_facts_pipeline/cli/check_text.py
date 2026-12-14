"""Deterministic text check of raw LLM extractions, one table per run (no LLM).

LLM extraction precision: an item is confirmed when its raw label, or another
surface form of the same normalised entity (other runs' labels, alias keys,
vocabulary labels), is found in the stream the LLM read (tables for evaluated
items, body for the others, the whole article for tasks). A composite label
("SME (bilinear)", "NELL-995 V1") may also be confirmed when its words (two at
least) occur in the same order within 150 characters. Errors: not found, rejected by the
normalisation (not a dataset, task outside the list, not a KGE model) and wrong
type (a known KGE model given as NS method, and the reverse). Counted apart, out
of the denominator: "Unknown" (abstention allowed by the prompt), excluded
metrics (out of scope) and evaluated items found only in the body
(context-supported: an abbreviation of the table expanded from the text; left
to the LLM judge).

Pooled relative recall: share of the entities confirmed in an article by any
run that this run extracted (articles present in every run). Missed by all:
entities of the vocabulary (confirmed strictly somewhere, right type, not
generic) found in an article by no run; candidates to adjudicate, not counted.

Matching follows the poster validators: whole-token match with flexible
separators; a trailing "+" is part of the name (HaSa+ != HaSa); dataset names
cannot be a prefix of another code (FB15k vs FB15k-237); case-insensitive in
precision; in the recall search a stylised token (FB15k, RatE) needs its exact
case. Numeric settings are not checked; code repositories are checked by URL.

    nofacts-check-text RUN [RUN ...] --md-dir MD [--out DIR]
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from no_facts_pipeline.core.loaders import load_body_stream, load_tables
from no_facts_pipeline.core.normalize import Normalizer, slug

REPO = Path(__file__).resolve().parents[3]
from no_facts_pipeline.cli.report import ONTO  # noqa: E402

CALIBRATION = REPO / "data" / "calibration_articles.txt"
EVAL = ("task", "dataset", "metric", "kge-eval", "ns-eval")
BODY = ("kge-body", "ns-body", "optimizer", "loss", "hardware", "code")
CATS = EVAL + BODY
FILLER = {"the", "a", "an", "of", "with", "on", "and", "using", "based", "function", "loss",
          "gpu", "gpus", "nvidia", "geforce", "tesla", "graphics", "card", "cards", "single",
          "memory", "ram", "core", "cpu", "cpus", "intel", "optimizer", "algorithm", "x",
          "et", "al", "w", "o", "s"}
GENERIC = {"gpu", "gpus", "cpu", "cpus", "cuda"}       # never searched for recall
UNKNOWN = re.compile(r"(?i)unknown|none|n/?a|-")
SEP = r"[\s\-_/.@]*"
REF_HEADING = re.compile(r"\n#+\s*(?:[0-9ivxIVX]+[\.\)]?\s*)?references\b", re.I)
CONFIRMED = ("label", "form", "window")


def calibration_ids() -> set[str]:
    return {l.split()[0] for l in CALIBRATION.read_text().splitlines() if l.strip() and not l.startswith("#")}


def stylized(tok: str) -> bool:
    return bool(re.search(r"[A-Z]", tok[1:])) or (len(tok) > 1 and tok.isupper())


@lru_cache(maxsize=None)
def pattern(form: str, mode: str, strict_bound: bool):
    toks = re.findall(r"[A-Za-z0-9]+", form)
    if not toks:
        return None
    if mode == "recall":
        core = SEP.join(re.escape(t) if stylized(t) else "(?i:" + re.escape(t) + ")" for t in toks)
    else:
        core = SEP.join("(?i:" + re.escape(t) + ")" for t in toks)
    core += r"\s*\+" if form.rstrip().endswith("+") else r"(?!\+)"   # R-GCN is not R-GCN+
    bound = r"[A-Za-z0-9\-_/]" if strict_bound else r"[A-Za-z0-9]"
    return re.compile(r"(?<!" + bound + ")" + core + r"(?!" + bound + ")")


@lru_cache(maxsize=None)
def compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def found(form: str, text: str, mode: str, strict_bound: bool) -> bool:
    if "".join(re.findall(r"[a-z0-9]+", form.lower())) not in compact(text):
        return False                                     # cheap necessary condition
    p = pattern(form, mode, strict_bound)
    return bool(p and p.search(text))


WINDOW = 150


def content_window(form: str, text: str, strict_bound: bool = False) -> bool:
    """The content words of a composite label (two at least), in the same order, within 150
    characters: a name split by a line break, a formula or an index ("SME (bilinear)",
    "ConvE + D-GCN", "NELL-995 V1", a hardware description)."""
    toks = [t for t in re.findall(r"[a-z0-9]+", form.lower()) if t not in FILLER and not re.fullmatch(r"\d+gb", t)]
    if len(toks) < 2:
        return False                                     # a single word needs an exact match
    b = r"[a-z0-9\-_/]" if strict_bound else r"[a-z0-9]"
    plus = form.rstrip().endswith("+")
    rx = [re.compile(r"(?<!" + b + ")" + re.escape(t) + (r"\s*\+" if plus and i == len(toks) - 1 else r"(?!\+)")
                     + r"(?!" + b + ")") for i, t in enumerate(toks)]
    low = text.lower()
    for m in rx[0].finditer(low):
        pos, end = m.end(), m.start() + WINDOW
        for r in rx[1:]:
            n = r.search(low, pos, end)
            if not n:
                break
            pos = n.end()
        else:
            return True
    return False


def url_key(u: str) -> str:
    u = re.sub(r"(?i)^https?://(www\.)?", "", u.strip()).rstrip("/.").removesuffix(".git")
    return re.sub(r"\s+", "", u.lower())


class Checker:
    def __init__(self, norm: Normalizer):
        self.n = norm
        self.tasks = {s for s, _ in norm.labels["task"].values()}
        self.vocab_forms = defaultdict(set)              # (kind, key) -> vocabulary labels
        for kind in ("task", "metric"):
            for lab, (s, pref) in norm.labels[kind].items():
                self.vocab_forms[(kind, s)] |= {pref, lab.replace("-", " ")}
        self.alias_forms = defaultdict(set)             # (kind, key) -> alias keys as words
        for kind, table in (("kge", norm.kge_aliases), ("ns", norm.ns_aliases)):
            for k, v in table.items():
                if v:
                    self.alias_forms[(kind, v)].add(k.replace("-", " "))
        for kind, table in norm.setting_aliases.items():
            for k, v in table.items():
                if v:
                    self.alias_forms[(kind, v)].add(k.replace("-", " "))
        self.known_kge = set(norm.kge_family) | {v for v in norm.kge_aliases.values() if v}
        self.known_ns = set(norm.ns_category) | {v for v in norm.ns_aliases.values() if v}

    def normalise(self, cat: str, raw: str) -> tuple[str | None, str]:
        """(key, status): ok | rejected | wrong-type | neutral | abstain."""
        n = self.n
        if cat in ("kge-eval", "kge-body", "ns-eval", "ns-body") and UNKNOWN.fullmatch(raw.strip()):
            return "unknown", "abstain"
        if cat == "code":
            return url_key(raw), "ok"
        if cat == "task":
            t = n.task(raw)
            if not t:
                return None, "rejected"
            return t[0], "ok" if t[0] in self.tasks else "rejected"
        if cat == "dataset":
            d = n.dataset(raw)
            return (d[0], "ok") if d else (slug(raw), "rejected")
        if cat == "metric":
            if n.is_excluded_metric(raw):
                return slug(raw), "neutral"
            m = n.metric(raw)
            return (m[0], "ok") if m else (slug(raw), "neutral")
        if cat.startswith("kge"):
            k = n.kge_model(raw)
            if not k:
                return slug(raw), "rejected"
            wrong = k[0] in self.known_ns and k[0] not in self.known_kge
            return k[0], "wrong-type" if wrong else "ok"
        if cat.startswith("ns"):
            k = n.ns_method(raw)
            if not k:
                return slug(raw), "rejected"
            wrong = k[0] in self.known_kge and k[0] not in self.known_ns
            return k[0], "wrong-type" if wrong else "ok"
        if cat == "hardware":
            return slug(n.hardware(raw)), "ok"
        kind = "loss-function" if cat == "loss" else "optimizer"
        c = n.setting_concept(kind, raw)
        return (c[0], "ok") if c else (slug(raw), "ok")

    def kind(self, cat: str) -> str:
        return {"kge-eval": "kge", "kge-body": "kge", "ns-eval": "ns", "ns-body": "ns",
                "loss": "loss-function"}.get(cat, cat)


def items(body: dict, tables: dict) -> dict[str, list[str]]:
    out = defaultdict(list)
    for c in tables.get("Configurations") or []:
        for cat, field in (("task", "Task"), ("dataset", "Dataset"), ("metric", "Metric"),
                           ("kge-eval", "KGEModel"), ("ns-eval", "NSMethod")):
            v = (c.get(field) or "").strip()
            if v:
                out[cat].append(v)
    out["kge-body"] = list(body.get("proposedKGEModels") or []) + list(body.get("mentionedKGEModels") or [])
    out["ns-body"] = list(body.get("proposedNSMethods") or []) + list(body.get("mentionedNSMethods") or [])
    ts = body.get("trainingSettings") or {}
    out["optimizer"] = list(ts.get("optimizers") or [])
    out["loss"] = list(ts.get("lossFunctions") or [])
    out["hardware"] = list(ts.get("hardware") or [])
    out["code"] = [r.get("url", "") if isinstance(r, dict) else str(r) for r in body.get("codeRepositories") or []]
    return out


def load_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--all-articles", action="store_true",
                    help="every article of every run (for the KG), development articles included")
    args = ap.parse_args()
    norm = Normalizer(Path(ONTO) / "ns4kge-kge-vocab.ttl", REPO / "normalization" / "aliases.json")
    ck = Checker(norm)
    runs = [Path(r) for r in args.runs]
    names = [r.name for r in runs]
    out = Path(args.out or runs[0].parent / "_validation" / "text_check")
    out.mkdir(parents=True, exist_ok=True)
    skip = set() if args.all_articles else calibration_ids()
    arts = sorted(p.stem for p in Path(args.md_dir).glob("A*.md") if p.stem not in skip)

    # 1. extracted items: ext[run][art][cat][key] = {"raws": set, "status": str}
    ext = {r: {} for r in names}
    raws_of = defaultdict(set)                           # (kind, key) -> raw labels, all runs
    missing = defaultdict(list)
    for run, rname in zip(runs, names):
        for a in arts:
            b, t = load_json(run / a / "body.json"), load_json(run / a / "tables.json")
            if b is None and t is None:
                missing[rname].append(a)
                continue
            per = defaultdict(dict)
            for cat, vals in items(b or {}, t or {}).items():
                for raw in vals:
                    key, status = ck.normalise(cat, raw)
                    if not key:
                        continue
                    e = per[cat].setdefault(key, {"raws": set(), "status": status})
                    e["raws"].add(raw)
                    if status == "ok":
                        raws_of[(ck.kind(cat), key)].add(raw)
            ext[rname][a] = per

    def forms(cat, key, raws):
        k = ck.kind(cat)
        f = set(raws) | raws_of[(k, key)] | ck.alias_forms[(k, key)] | ck.vocab_forms[(k, key)] | {key.replace("-", " ")}
        if cat == "hardware":
            f |= {norm.hardware(r) for r in raws}
        return f

    if args.all_articles:
        common = [a for a in arts if any(a in ext[r] for r in names)]
    else:
        common = [a for a in arts if all(a in ext[r] for r in names)]
    ext = {r: {a: ext[r][a] for a in common if a in ext[r]} for r in names}

    # 2. precision
    texts = {}
    for a in arts:
        md = Path(args.md_dir) / f"{a}.md"
        body = REF_HEADING.split(load_body_stream(md))[0]
        tab = load_tables(md)
        raw_md = md.read_text(encoding="utf-8")
        texts[a] = {"body": body, "tables": tab, "all": body + "\n" + tab,
                    "urls": re.sub(r"\s+", "", raw_md.lower())}
    rows = []
    for rname in names:
        for a, per in ext[rname].items():
            for cat, ents in per.items():
                strict = cat == "dataset"
                for key, e in ents.items():
                    if e["status"] in ("abstain", "neutral"):
                        e["found"], e["how"] = False, ""
                        rows.append([rname, a, cat, key, " | ".join(sorted(e["raws"])), e["status"], ""])
                        continue
                    if cat == "code":
                        e["how"] = "label" if key and key in texts[a]["urls"] else ""
                        e["found"] = bool(e["how"])
                        rows.append([rname, a, cat, key, " | ".join(sorted(e["raws"])), e["status"], e["how"]])
                        continue
                    fs = forms(cat, key, e["raws"])
                    src = texts[a]["all" if cat == "task" else "tables" if cat in EVAL else "body"]   # tasks: rarely in tables
                    how = ""
                    if any(found(r, src, "precision", strict) for r in e["raws"]):
                        how = "label"
                    elif any(found(f, src, "precision", strict) for f in fs):
                        how = "form"
                    elif any(content_window(f, src, strict) for f in fs):
                        how = "window"
                    elif any(found(f, texts[a]["all"], "precision", strict) for f in fs):
                        how = "other-stream"                     # e.g. evaluated item only in the body
                    e["found"], e["how"] = how in ("label", "form", "window"), how
                    rows.append([rname, a, cat, key, " | ".join(sorted(e["raws"])), e["status"], how])

    # 3. pooled recall and misses by all
    vocab = defaultdict(set)                             # cat -> keys confirmed somewhere
    for rname in names:
        for a, per in ext[rname].items():
            for cat, ents in per.items():
                vocab[cat] |= {k for k, e in ents.items()
                               if e["status"] == "ok" and e["how"] in ("label", "form") and k not in GENERIC}
    vocab["code"] = set()                                # repositories are article-specific
    recall_forms = {}
    for cat in CATS:
        for key in vocab[cat]:
            fs = {f for f in raws_of[(ck.kind(cat), key)] | ck.vocab_forms[(ck.kind(cat), key)]
                  if len(re.sub(r"[^A-Za-z0-9]", "", f)) >= 3
                  and (len(re.findall(r"[A-Za-z0-9]+", f)) >= 2 or re.search(r"\d", f)
                       or stylized(f) or cat == "dataset")}   # not "Random", "Base", "Normal"
            if fs:
                recall_forms[(cat, key)] = fs
    pool = defaultdict(set)
    for rname in names:
        for a, per in ext[rname].items():
            for cat, ents in per.items():
                pool[(a, cat)] |= {k for k, e in ents.items() if e["status"] == "ok" and e["found"]}
    cands = []
    for a in common:
        for cat in CATS:
            seen = set().union(*(set(ext[r].get(a, {}).get(cat, {})) for r in names))
            text = texts[a]["tables" if cat in EVAL else "body"]
            for key in vocab[cat] - seen - GENERIC:
                fs = recall_forms.get((cat, key))
                if fs and any(found(f, text, "recall", cat == "dataset") for f in fs):
                    cands.append([a, cat, key, " | ".join(sorted(fs))[:120]])

    # 4. summary
    def stats(rname, cat):
        n = abst = ctx = neutral = err_nf = err_rej = err_type = ok = win = hits = pooled = 0
        for a, per in ext[rname].items():
            ents = per.get(cat, {})
            for e in ents.values():
                n += 1
                st_ = e["status"]
                if st_ == "abstain":
                    abst += 1
                elif st_ == "neutral":
                    neutral += 1
                elif st_ == "rejected":
                    err_rej += 1
                elif st_ == "wrong-type":
                    err_type += 1
                elif e["how"] == "other-stream" and cat != "task":
                    ctx += 1
                elif e["found"]:
                    ok += 1
                    win += e["how"] == "window"
                else:
                    err_nf += 1
            p = pool[(a, cat)]
            pooled += len(p)
            hits += len(p & set(ents))
        den = ok + err_nf + err_rej + err_type
        pct = lambda x, y: f"{100 * x / y:.1f}" if y else "–"
        return [n, abst, neutral + ctx, den, err_nf, err_rej, err_type, pct(ok, den), pct(win, den), pct(hits, pooled)]

    nc = defaultdict(int)
    for c in cands:
        nc[c[1]] += 1
    gone = sorted(set(arts) - set(common))
    L = ["# Contrôle textuel déterministe des extractions LLM", "",
         f"{len(common)} articles : 10 articles de développement exclus"
         + (f", absents d'un run : {', '.join(gone)}" if gone else "") + ". Unité : entité normalisée distincte par article.", "",
         "Colonnes : extraits ; Unknown (abstention) ; à part (métriques hors périmètre, et éléments évalués trouvés "
         "seulement dans le texte, laissés au juge) ; évalués = dénominateur ; erreurs : non trouvés, rejetés par la "
         "normalisation, mauvais type ; précision d'extraction ; dont part confirmée par la fenêtre ; rappel relatif "
         "(union des trois runs). La présence d'un nom ne prouve pas son rôle (bon tableau, bonne ligne) : c'est le juge LLM.", ""]
    for rname in names:
        L += [f"## {rname}", "",
              "| catégorie | extraits | Unknown | à part | évalués | non trouvés | rejetés | mauvais type | précision % | dont fenêtre % | rappel % |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for cat in CATS:
            L.append(f"| {cat} | " + " | ".join(map(str, stats(rname, cat))) + " |")
        L.append("")
    L += ["## Manqués par les trois runs (candidats à arbitrer)", "",
          "| catégorie | candidats |", "|---|---:|"] + [f"| {c} | {nc[c]} |" for c in CATS if c != "code"] + [""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    with open(out / "items.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["run", "article", "category", "key", "raw", "status", "how"]] + rows)
    with open(out / "missed_by_all.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["article", "category", "key", "forms"]] + cands)
    print("\n".join(L))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
