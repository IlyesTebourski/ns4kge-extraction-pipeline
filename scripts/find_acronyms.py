"""
Proposes component aliases "full name -> acronym" from the articles themselves.

An article introduces a method once as "Full Name (ACRONYM)" and other articles cite the
acronym only, so the two names must be one component. For every NS method and KGE model
name extracted from an article, the script looks for that name followed by a parenthesised
acronym in the article, and proposes slug(name) -> slug(acronym).

Deterministic and conservative: the name must be a name extracted from that article, the
acronym must contain a capital letter and no space, and a name that is already a canonical
target or already has a category / family is left alone. A generic name ("adaptive negative
sampling", "matrix factorization") is merged only if every article that uses it introduces the
same acronym: otherwise one article's acronym would absorb other methods of the same name.
Existing aliases take precedence.

    uv run python scripts/find_acronyms.py RUN_DIR [RUN_DIR ...] --md-dir MD [--write]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from no_facts_pipeline.core.normalize import slug

ALIASES = Path(__file__).parents[1] / "normalization" / "aliases.json"
KINDS = {"ns": ("ns_method_aliases", "ns_category", ("proposedNSMethods", "mentionedNSMethods"), "NSMethod"),
         "kge": ("kge_model_aliases", "kge_family", ("proposedKGEModels", "mentionedKGEModels"), "KGEModel")}
ACRONYM = r"\s*\(\s*([A-Za-z][\w\-²+.]{0,14}[\w²+])\s*\)"


def names(run_dirs, art, body_keys, table_key):
    out = set()
    for run in run_dirs:
        d = run / art
        try:
            body = json.loads((d / "body.json").read_text())
            tables = json.loads((d / "tables.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for k in body_keys:
            out.update(x for x in body.get(k) or [] if x)
        out.update(c.get(table_key) for c in tables.get("Configurations") or [] if c.get(table_key))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--md-dir", type=Path, required=True)
    ap.add_argument("--write", action="store_true", help="add the proposals to aliases.json")
    args = ap.parse_args()
    table = json.loads(ALIASES.read_text(encoding="utf-8"))
    arts = sorted({p.name for r in args.runs for p in r.iterdir() if p.is_dir() and p.name[0] == "A"})
    found = {}
    for kind, (alias_key, cat_key, body_keys, table_key) in KINDS.items():
        aliases, cats = table[alias_key], table[cat_key]
        targets = {v for v in aliases.values() if v}
        final = lambda s: aliases.get(s) or s
        prop = defaultdict(set)
        used_in = defaultdict(set)                 # full-name slug -> articles extracting it
        for art in arts:
            for name in names(args.runs, art, body_keys, table_key):
                used_in[slug(name)].add(art)
        for art in arts:
            md = args.md_dir / f"{art}.md"
            if not md.exists():
                continue
            text = md.read_text(encoding="utf-8", errors="replace")
            for name in names(args.runs, art, body_keys, table_key):
                if len(name) < 8 or not re.search(r"\s", name.strip()):
                    continue                      # already short: not a full name
                full = slug(name)
                if full in aliases or full in targets or full in cats:
                    continue
                for m in re.finditer(re.escape(name.strip()) + ACRONYM, text, re.IGNORECASE):
                    acr = m.group(1)
                    if not re.search(r"[A-Z]", acr) or re.fullmatch(r"(?i)\d{4}\w?|et|al|ours|base|full|this work", acr):
                        continue
                    target = final(slug(acr))
                    if target and target != full:
                        prop[full].add((target, art, name, acr))
        # one target per full name; skip conflicting proposals
        found[kind] = {f: next(iter(v)) for f, v in prop.items()
                       if len({t for t, *_ in v}) == 1 and used_in[f] <= {a for _, a, *_ in v}}
        for f, (t, art, name, acr) in sorted(found[kind].items()):
            print(f"{kind}\t{art}\t{name} ({acr})\t{f} -> {t}")
    if args.write:
        text = ALIASES.read_text(encoding="utf-8")
        for kind, (alias_key, *_rest) in KINDS.items():
            merged = {**{f: t for f, (t, *_x) in found[kind].items()}, **table[alias_key]}
            start = text.index(f'"{alias_key}": {{')
            end = text.index("\n }", start) + 3
            block = (f'"{alias_key}": {{\n'
                     + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in merged.items())
                     + "\n }")
            text = text[:start] + block + text[end:]
        json.loads(text)
        ALIASES.write_text(text, encoding="utf-8")
        print(f"written: {sum(len(v) for v in found.values())} aliases -> {ALIASES}")


if __name__ == "__main__":
    main()
