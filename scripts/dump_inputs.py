"""Write, for each article, exactly what the pipeline sends to the LLM, plus a
sheet of what the code removed or added. No LLM call.

    python scripts/dump_inputs.py --md-dir MD_DIR --corpus inclus_217.csv \
        --out OUT_DIR A005 A253 ...

OUT_DIR/<ID>/body_input.md     body stream (text, no tables, no references, + hyperparameter tables)
OUT_DIR/<ID>/tables_input.md   tables stream (charts removed); the ARTICLE CONTEXT line with the
                               names found by the body stream is added at run time
OUT_DIR/<ID>/sheet.md          metadata, sizes, tables kept / removed, to check by hand

These files contain article text: keep them local, do not publish them.
"""

import argparse
import csv
import re
from pathlib import Path

from no_facts_pipeline.core.loaders import (HYPERPARAM_CAPTION_RE, chart_tables, extract_tables,
                                            is_chart, load_body, load_body_stream, load_tables,
                                            not_results_reason)

TAG_RE = re.compile(r"<[^>]+>")


def sheet(aid: str, md: Path, meta: dict) -> str:
    tables = extract_tables(md)
    flagged = chart_tables(md)
    body, body_stream, tables_stream = load_body(md), load_body_stream(md), load_tables(md)
    raw = md.read_text(encoding="utf-8", errors="replace")
    L = [f"# {aid} — {meta.get('titre', '').strip()}", "",
         f"- Year: {meta.get('annee', '')} · type: {meta.get('type', '')} · setting (corpus): "
         f"{meta.get('setting', '')} · DOI: {meta.get('doi', '')}",
         f"- Datasets / metrics (corpus table): {meta.get('datasets', '')} / {meta.get('metriques', '')}",
         f"- .md: {len(raw):,} characters · body stream: {len(body_stream):,} (≈ {len(body_stream) // 4:,} tokens) "
         f"· tables stream: {len(tables_stream):,} (≈ {len(tables_stream) // 4:,} tokens)",
         f"- References removed: {len(raw) - len(body) - sum(len(t['html']) for t in tables):,} characters (approx.)",
         "", "## Tables", "",
         "| # | label | caption | sent to | why |", "|---|---|---|---|---|"]
    for i, t in enumerate(tables):
        chart = is_chart(tables, i, flagged)
        hp = HYPERPARAM_CAPTION_RE.search(t["caption"]) and not chart
        nr = None if chart else not_results_reason(t["caption"])
        to = [] if chart or nr else ["tables"]
        to += ["body"] if hp else []
        where = " + ".join(to) or "—"
        why = []
        if chart:
            why.append("chart (label Figure)" if t["label"].startswith("Figure") else "chart (parsing control)")
        elif i in flagged:
            why.append("flagged by the control but kept (unique 'Table k' label)")
        if nr:
            why.append(f"not a results table (caption: '{nr}')")
        cap = TAG_RE.sub("", t["caption"]).replace("|", "/")[:110]
        L.append(f"| {i} | {t['label']} | {cap} | {where} | {'; '.join(why)} |")
    L += ["", "## Check by hand before the run", "",
          "- [ ] body_input.md: no table left, no reference list, appendices present",
          "- [ ] tables_input.md: every results table present, no chart",
          "- [ ] removed tables above are really charts", "",
          "## Check by hand after the run", "",
          "See `../runs/_compare/<runs>/to_check.csv` and `report.md`; the corrected outputs go to "
          f"`../gold/{aid}/body.json` and `../gold/{aid}/tables.json`.", ""]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("articles", nargs="+")
    p.add_argument("--md-dir", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.corpus, encoding="utf-8-sig") as f:
        corpus = {r["id"]: r for r in csv.DictReader(f)}
    for aid in a.articles:
        md = Path(a.md_dir) / f"{aid}.md"
        d = Path(a.out) / aid
        d.mkdir(parents=True, exist_ok=True)
        (d / "body_input.md").write_text(load_body_stream(md), encoding="utf-8")
        (d / "tables_input.md").write_text(load_tables(md), encoding="utf-8")
        (d / "sheet.md").write_text(sheet(aid, md, corpus.get(aid, {})), encoding="utf-8")
        print(f"{aid}: {d}")


if __name__ == "__main__":
    main()
