"""
core/parsers.py

Parsing raw LLM outputs.
"""

import json
import re


def parse_json(raw: str) -> dict:
    """Parse the JSON object returned by an LLM.

    Strips Markdown code fences; if text surrounds the object, keeps the span
    from the first '{' to the last '}'. Raises json.JSONDecodeError otherwise.
    """
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start:end + 1])
