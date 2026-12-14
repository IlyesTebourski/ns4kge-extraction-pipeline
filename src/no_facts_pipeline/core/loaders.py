"""
core/loaders.py

Reading parsed articles (Markdown with HTML tables) and prompts. No API calls.

The article is split into two input streams:
- body:   text without tables and without the reference list (appendices kept,
          because hyperparameters are often reported there);
- tables: every HTML table, preceded by its caption when one is found, and
          labelled ("Table 3", "TABLE IV", or "Unlabelled table k").
"""

import json
import hashlib
import re
from pathlib import Path

TABLE_RE = re.compile(r"<table\b[\s\S]*?</table>", re.IGNORECASE)
# "Table 3", "TABLE IV", "Tab. 2", "Figure 5" (LlamaParse turns some charts into
# tables), optionally bold, at the start of a line.
CAPTION_RE = re.compile(
    r"^\W{0,4}(table|tab\.|figure|fig\.)\s*([0-9]+|[ivxlc]+)\b[^\n]*",
    re.IGNORECASE | re.MULTILINE,
)
TAG_RE = re.compile(r"<[^>]+>")
# "## References", "## **References**", "REFERENCES", "7. Bibliography:", "R EFERENCES"
REFERENCES_RE = re.compile(
    r"^#{0,6}\s*[*_]*\s*(\d+\.?\s*)?(r\s?e\s?f\s?e\s?r\s?e\s?n\s?c\s?e\s?s?|bibliography)\s*[*_:.]*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
# Table fragments LlamaParse sometimes emits outside any <table> (from charts).
ORPHAN_TABLE_RE = re.compile(r"<thead\b[\s\S]*?</thead>|<tbody\b[\s\S]*?</tbody>|</?(table|thead|tbody|tr|td|th)\b[^>]*>",
                             re.IGNORECASE)
HEADING_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
CAPTION_WINDOW = 400  # characters searched before/after a table for its caption


def load_prompt(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _norm_heading(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", h.lower()).strip()


def strip_references(text: str) -> str:
    """Remove the reference list but keep what follows it (appendices).

    The list runs from the References heading to the next Markdown heading,
    skipping running page headers inside the list (a heading that repeats one
    seen before, typically the article title).
    """
    m = REFERENCES_RE.search(text)
    if not m:
        return _strip_unheaded_references(text)
    before, after = text[: m.start()], text[m.end():]
    seen = {_norm_heading(h.group(0)) for h in re.finditer(r"^#{1,6}\s+.*$", before, re.M)}
    for h in re.finditer(r"^#{1,6}\s+.*$", after, re.M):
        if _norm_heading(h.group(0)) not in seen and not REFERENCES_RE.match(h.group(0)):
            return before + after[h.start():]
    return before


REF_PARAGRAPH_RE = re.compile(
    r"\b(19|20)\d\d\b.*(et al|arxiv|proceedings|conference|journal|transactions|pp\.|vol\.|in proc)"
    r"|(et al|arxiv|proceedings|conference|journal|transactions|pp\.|vol\.|in proc).*\b(19|20)\d\d\b",
    re.IGNORECASE | re.DOTALL,
)


def _strip_unheaded_references(text: str, min_entries: int = 10, ratio: float = 0.8) -> str:
    """Fallback when no References heading exists: cut the final block of
    paragraphs that look like bibliography entries (>= min_entries, >= ratio)."""
    paras = [(m.start(), m.group(0)) for m in re.finditer(r"[^\n](?:.|\n(?!\s*\n))*", text)]
    content = [(i, p) for i, p in paras if len(p.strip()) > 20 and not p.lstrip().startswith("#")]
    is_ref = [bool(REF_PARAGRAPH_RE.search(p)) and len(p) < 800 for _, p in content]
    for k in range(len(content)):
        tail = is_ref[k:]
        if len(tail) < min_entries:
            break
        if is_ref[k] and sum(tail) / len(tail) >= ratio:
            return text[: content[k][0]].rstrip()
    return text


def load_body(path: str | Path) -> str:
    text = Path(path).read_text(encoding="utf-8")
    text = ORPHAN_TABLE_RE.sub("", TABLE_RE.sub("", text))
    return strip_references(text).strip()


def roman_to_int(s: str) -> int | None:
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    s = s.lower()
    if not s or any(c not in vals for c in s):
        return None
    total = 0
    for i, c in enumerate(s):
        v = vals[c]
        total += -v if i + 1 < len(s) and vals[s[i + 1]] > v else v
    return total


def table_label(caption: str) -> str | None:
    """'TABLE IV: ...' -> 'Table 4'; '**Table 3.** ...' -> 'Table 3'."""
    m = CAPTION_RE.match(caption.strip())
    if not m:
        return None
    kind = "Figure" if m.group(1).lower().startswith("fig") else "Table"
    num = m.group(2)
    n = int(num) if num.isdigit() else roman_to_int(num)
    return f"{kind} {n}" if n is not None else None


def _find_caption(text: str, start: int, end: int) -> str:
    """Caption inside the table header, else just before it (nearest), else just after."""
    inside = re.sub(r"\s+", " ", TAG_RE.sub(" ", text[start:end][:600])).strip()
    m = CAPTION_RE.match(inside)
    if m:
        return m.group(0)[:300].strip()
    window_before = text[max(0, start - CAPTION_WINDOW): start]
    before = list(CAPTION_RE.finditer(window_before))
    if before:
        return before[-1].group(0).strip()
    m = CAPTION_RE.search(text[end: end + CAPTION_WINDOW])
    return m.group(0).strip() if m else ""


def extract_tables(path: str | Path) -> list[dict]:
    """Return [{'label', 'caption', 'html'}] in document order."""
    text = Path(path).read_text(encoding="utf-8")
    tables = []
    for k, m in enumerate(TABLE_RE.finditer(text), 1):
        caption = _find_caption(text, m.start(), m.end())
        label = table_label(caption) if caption else None
        tables.append({
            "label": label or f"Unlabelled table {k}",
            "caption": caption,
            "html": m.group(0),
        })
    return tables


HYPERPARAM_CAPTION_RE = re.compile(
    r"hyper-?\s?param|parameter settings?|training (details|settings|configuration)"
    r"|implementation details|search (space|range)|best (settings|configuration)"
    r"|optimal (configurations?|settings?|parameters|hyper)|experimental settings?\.",
    re.IGNORECASE,
)


def load_body_stream(path: str | Path, index: str | Path | None = None) -> str:
    """Body stream given to the LLM: the body (see load_body) followed by the
    tables whose caption announces hyperparameters, so that training settings
    reported only in a table are not lost (the tables stream skips them)."""
    tables = extract_tables(path)
    flagged = chart_tables(path, index or FIGURE_TABLES)
    hp = [t for i, t in enumerate(tables)
          if HYPERPARAM_CAPTION_RE.search(t["caption"]) and not is_chart(tables, i, flagged)]
    body = load_body(path)
    if not hp:
        return body
    return body + "\n\nHYPERPARAMETER TABLES\n\n" + "\n\n".join(
        f"[{t['label']}] {t['caption']}\n{t['html']}" for t in hp)


# Tables that are not results tables, recognised by their caption.
# Always skipped: dataset statistics, ablations, examples / case studies.
NOT_RESULTS_ALWAYS_RE = re.compile(
    r"statistic|dataset (details|summary|description)|summary of (the )?datasets|ablation"
    r"|case stud|examples? (of|for)|human evaluation", re.IGNORECASE)
# Skipped unless the caption also announces results: hyperparameters, time, memory, size,
# sensitivity / analysis studies.
NOT_RESULTS_UNLESS_RE = re.compile(
    r"running time|training time|runtime|run time|time cost|memory|number of parameters"
    r"|parameter (size|count)|effects? of|impact of|influence of|sensitivity|analysis of|varying"
    r"|different (values|numbers?) of", re.IGNORECASE)
RESULTS_WORDS_RE = re.compile(
    r"result|performance|compar|link prediction|evaluation|MRR|Hits|accuracy|main", re.IGNORECASE)


def not_results_reason(caption: str) -> str | None:
    """Why a table is not a results table, from its caption alone; None if it may be one."""
    m = NOT_RESULTS_ALWAYS_RE.search(caption)
    if m:
        return m.group(0).lower()
    m = HYPERPARAM_CAPTION_RE.search(caption) or NOT_RESULTS_UNLESS_RE.search(caption)
    if m and not RESULTS_WORDS_RE.search(caption):
        return m.group(0).lower()
    return None


FIGURE_TABLES = Path(__file__).resolve().parents[3] / "data" / "figure_tables.json"


def chart_tables(path: str | Path, index: str | Path = FIGURE_TABLES) -> set[int]:
    """Positions of the tables the parsing control classifies as charts
    (scripts/figure_tables.py). Empty if the article is not in the index;
    error if the .md changed since the index was built."""
    path = Path(path)
    if not Path(index).exists():
        return set()
    entry = json.loads(Path(index).read_text(encoding="utf-8")).get(path.stem)
    if entry is None:
        return set()
    if entry["md_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"{path.name} changed since {Path(index).name} was built: rerun scripts/figure_tables.py")
    return set(entry["chart_tables"])


def is_chart(tables: list[dict], i: int, flagged: set[int]) -> bool:
    """Deterministic rule for dropping a table built from a figure:
    - labelled "Figure k", unless the article captions no table as "Table"
      (some papers caption their tables "Figure");
    - flagged by the control (rows not found in the PDF), unless labelled
      "Table k" with no other unflagged "Table k" (control false positive on
      complex real tables; when a twin exists, the flagged one is a chart that
      borrowed a nearby caption)."""
    label = tables[i]["label"]
    has_table_labels = any(t["label"].startswith("Table") for t in tables)
    if label.startswith("Figure") and has_table_labels:
        return True
    if i not in flagged:
        return False
    if not label.startswith("Table"):
        return True
    return any(t["label"] == label and j != i and j not in flagged for j, t in enumerate(tables))


def load_tables(path: str | Path, index: str | Path = FIGURE_TABLES) -> str:
    """Tables stream given to the LLM: each table headed by its label and
    caption; removed in code: tables built from figures (is_chart) and tables
    that are not results tables by their caption (not_results_reason).
    Hyperparameter tables go to the body stream instead (load_body_stream)."""
    tables = extract_tables(path)
    flagged = chart_tables(path, index)
    parts = []
    for i, t in enumerate(tables):
        if is_chart(tables, i, flagged) or not_results_reason(t["caption"]):
            continue
        head = f"[{t['label']}]"
        if t["caption"]:
            head += f" {t['caption']}"
        parts.append(f"{head}\n{t['html']}")
    return "\n\n".join(parts)
