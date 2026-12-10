"""Build data/figure_tables.json: for each article, the positions (in <table>
order) of the tables that the parsing control classifies as charts converted
into tables (< 50 % of their rows found in the PDF; check_table(...)["fig"]).

It reuses the control's own code (eval_strict.py) and needs the PDFs, pymupdf
and lxml. Run once per parse of the corpus:

    python scripts/figure_tables.py --control <dir with eval_strict.py> \
        --corpus <dir with md/ and pdfs/> --out data/figure_tables.json
"""
import argparse, hashlib, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path


def one(aid, control, corpus):
    sys.path.insert(0, control)
    from eval_strict import PdfIndex, html_grid, check_table
    pdf = PdfIndex(Path(corpus) / "pdfs" / f"{aid}.pdf")
    raw = (Path(corpus) / "md" / f"{aid}.md").read_bytes()
    md = raw.decode("utf-8", errors="replace")
    figs = []
    for k, m in enumerate(re.finditer(r"<table\b[\s\S]*?</table>", md, re.I)):
        try:
            g, s = html_grid(m.group(0))
        except Exception:
            continue
        r = check_table(pdf, g, s) if g else None
        if r and r["fig"]:
            figs.append(k)
    return aid, {"md_sha256": hashlib.sha256(raw).hexdigest(), "chart_tables": figs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = sorted(p.stem for p in (Path(a.corpus) / "md").glob("*.md"))
    with ProcessPoolExecutor() as ex:
        res = dict(ex.map(partial(one, control=a.control, corpus=a.corpus), ids))
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("articles", len(res), "| chart tables", sum(len(v["chart_tables"]) for v in res.values()))
