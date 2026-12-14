"""
core/parsers.py

Parsing raw LLM outputs.
"""

import json
import re


# A backslash that does not start a JSON escape we keep (\\, \", \/, \uXXXX),
# e.g. LaTeX in a name: "$\epsilon$-truncated". Used only when strict parsing fails.
ESCAPE = re.compile(r'\\(\\|"|/|u[0-9a-fA-F]{4}|.)', re.DOTALL)


def _keep_lone_backslashes(s: str) -> str:
    return ESCAPE.sub(lambda m: m.group(0) if len(m.group(1)) > 1 or m.group(1) in '\\"/'
                      else "\\\\" + m.group(1), s)


def _candidates(raw: str) -> list[str]:
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    out = [cleaned]
    out += list(reversed(re.findall(r"```(?:json)?\s*\n(.*?)```", raw, re.DOTALL)))
    end = cleaned.rfind("}")
    starts = [cleaned.find("{")] + [m.start() for m in re.finditer(r"(?m)^\{", cleaned)]
    out += [cleaned[s:end + 1] for s in starts if s != -1 and end > s]
    return out


def parse_json(raw: str) -> dict:
    """Parse the JSON object returned by an LLM.

    Tries, in order: the whole output without Markdown fences; each fenced
    code block, last first; the span from the first '{' to the last '}'; the
    span from each '{' that starts a line to the last '}' (text before the
    object may itself contain braces, e.g. "ModulE_{R,C}"). If none parses,
    tries them again with lone backslashes (LaTeX such as "$\\alpha$") kept
    as literal characters. Raises json.JSONDecodeError if nothing parses.
    """
    cands = _candidates(raw)
    error = None
    for fix in (lambda s: s, _keep_lone_backslashes):
        for c in cands:
            try:
                return json.loads(fix(c))
            except json.JSONDecodeError as exc:
                error = error or exc
    raise error
