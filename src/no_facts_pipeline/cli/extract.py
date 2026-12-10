"""Run LLM extraction on parsed articles; one folder per run, nothing overwritten.

    nofacts-extract MD_DIR --model models/sonnet-5-5.json [--articles A004 A005]
                    [--run-id ID] [--workers 4] [--runs-dir ../ns4kge-kg/runs]

Layout of a run (run id defaults to <model name>_v<prompt version>):
    runs/<run_id>/run.json          model config, prompts (sha256), pipeline commit
    runs/<run_id>/log.jsonl         one line per LLM call (every attempt is kept)
    runs/<run_id>/<ARTICLE>/body.json, tables.json            parsed outputs
    runs/<run_id>/<ARTICLE>/body.raw.txt, tables.raw.txt      raw outputs

Re-running the same run id resumes: an output is reused only if it was produced
from the same .md (sha256 in <stream>.meta.json); the tables output also requires the
same body output. A changed .md is therefore re-extracted, body and tables.
Exit code 1 if any article failed, so a script cannot chain on a partial run.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from no_facts_pipeline.core.llm import COMPLETE, ModelConfig, call
from no_facts_pipeline.core.loaders import load_body_stream, load_prompt, load_tables
from no_facts_pipeline.core.parsers import parse_json
from no_facts_pipeline.core.schema import CHECKS

REPO = Path(__file__).resolve().parents[3]
STREAMS = ("body", "tables")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pipeline_version() -> str:
    try:
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain",
                                         "--", "src", "prompts", "normalization", "data"],
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def load_parse_log(path: Path | None) -> dict[str, str]:
    """Article id -> parser description, from the corpus parse_log.csv."""
    if not path or not path.is_file():
        return {}
    out = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["id"]] = f"LlamaParse ({row.get('tier', '')}, {row.get('version', '')})"
    return out


def tables_context(body: dict, tables: str) -> str:
    """Tables stream: tables preceded by the names found in the body stream."""
    def names(key):
        return ", ".join(body.get(key) or [])
    return (
        "ARTICLE CONTEXT (names found in the article text; use them when a table "
        "entry clearly abbreviates one of them):\n"
        f"- Proposed NS methods: {names('proposedNSMethods')}\n"
        f"- Proposed KGE models: {names('proposedKGEModels')}\n"
        f"- Mentioned NS methods: {names('mentionedNSMethods')}\n"
        f"- Mentioned KGE models: {names('mentionedKGEModels')}\n\n"
        f"TABLES:\n{tables}"
    )


class Run:
    def __init__(self, args):
        load_dotenv(REPO / ".env")              # repo-local keys, if any
        load_dotenv(REPO.parents[1] / ".env")   # project root (ESWC2027/.env)
        self.cfg = ModelConfig(**json.loads(Path(args.model).read_text(encoding="utf-8")))
        self.prompt_version = args.prompt_version
        self.prompts = {s: Path(args.prompt_dir) / f"{s}_v{args.prompt_version}.txt" for s in STREAMS}
        self.prompt_text = {s: load_prompt(p) for s, p in self.prompts.items()}
        self.run_id = args.run_id or f"{self.cfg.name}_v{args.prompt_version}"
        self.dir = Path(args.runs_dir) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "log.jsonl"
        self.lock = threading.Lock()
        self.stats: dict[str, Counter] = defaultdict(Counter)   # per article, this session
        self.parsers = load_parse_log(Path(args.parse_log) if args.parse_log else None)
        self.pipeline_version = pipeline_version()
        meta_path = self.dir / "run.json"
        meta = {
            "run_id": self.run_id,
            "model_config": self.cfg.to_dict(),
            "prompt_version": self.prompt_version,
            "prompts": {s: {"file": str(p.name), "sha256": sha256_text(self.prompt_text[s])}
                        for s, p in self.prompts.items()},
            "pipeline_version": self.pipeline_version,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if meta_path.exists():
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old["prompts"] != meta["prompts"] or old["model_config"] != meta["model_config"]:
                raise SystemExit(f"[ERROR] {self.run_id} exists with other prompts or model "
                                 "config; use a new --run-id.")
        else:
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def log(self, entry: dict) -> None:
        with self.lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def call_stream(self, article: str, stream: str, md_path: Path, document: str,
                    body_sha: str | None = None) -> dict:
        entry = {
            "run_id": self.run_id, "article_iri": article, "stream": stream,
            "provider": self.cfg.provider, "model_requested": self.cfg.model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prompt_version": f"{stream}_v{self.prompt_version}",
            "prompt_sha256": sha256_text(self.prompt_text[stream]),
            "input_md_sha256": sha256_file(md_path),
            "input_sha256": sha256_text(document),
            "parser": self.parsers.get(article, "unknown"),
            "pipeline_version": self.pipeline_version,
        }
        try:
            res = call(self.cfg, self.prompt_text[stream], document)
        except Exception as exc:  # API error: logged, article marked failed
            entry.update({"error": f"{type(exc).__name__}: {exc}", "json_valid": False})
            self.log(entry)
            raise
        entry.update({k: res.get(k) for k in ("model_returned", "served_by", "finish_reason",
                                              "refusal_category", "input_tokens", "output_tokens",
                                              "reasoning_tokens", "cost_usd", "cost_source", "latency_s",
                                              "sdk")})
        with self.lock:
            st = self.stats[article]
            st["calls"] += 1
            for k in ("latency_s", "input_tokens", "output_tokens", "cost_usd"):
                st[k] += res.get(k) or 0
        entry["params_sent"] = res["params_sent"]
        entry["raw_output"] = res["text"]
        try:
            parsed = parse_json(res["text"])
            entry["json_valid"] = True
            entry["schema_errors"] = CHECKS[stream](parsed)
        except Exception:
            parsed, entry["json_valid"], entry["schema_errors"] = None, False, ["invalid JSON"]
        complete = res["finish_reason"] in COMPLETE
        entry["ok"] = complete and not entry["schema_errors"]
        self.log(entry)
        out = self.dir / article
        out.mkdir(exist_ok=True)
        (out / f"{stream}.raw.txt").write_text(res["text"], encoding="utf-8")
        for f in (out / f"{stream}.json", out / f"{stream}.meta.json"):
            f.unlink(missing_ok=True)           # never leave a stale output next to a failed call
        if not complete:
            raise RuntimeError(f"{stream}: finish_reason={res['finish_reason']}")
        if entry["schema_errors"]:
            raise RuntimeError(f"{stream}: {'; '.join(entry['schema_errors'][:3])}")
        text = json.dumps(parsed, indent=2, ensure_ascii=False)
        (out / f"{stream}.json").write_text(text, encoding="utf-8")
        meta = {"input_md_sha256": entry["input_md_sha256"], "prompt_sha256": entry["prompt_sha256"],
                "output_sha256": sha256_text(text)}
        if body_sha:
            meta["body_output_sha256"] = body_sha
        (out / f"{stream}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return parsed

    def _reusable(self, article: str, stream: str, md_sha: str, body_sha: str | None = None) -> bool:
        out, meta = self.dir / article / f"{stream}.json", self.dir / article / f"{stream}.meta.json"
        if not (out.exists() and meta.exists()):
            return False
        m = json.loads(meta.read_text(encoding="utf-8"))
        return (m.get("input_md_sha256") == md_sha
                and m.get("prompt_sha256") == sha256_text(self.prompt_text[stream])
                and m.get("output_sha256") == sha256_text(out.read_text(encoding="utf-8"))
                and (body_sha is None or m.get("body_output_sha256") == body_sha))

    def _body_sha(self, article: str) -> str:
        return sha256_text((self.dir / article / "body.json").read_text(encoding="utf-8"))

    def done(self, md_path: Path) -> bool:
        article, md_sha = md_path.stem, sha256_file(md_path)
        return (self._reusable(article, "body", md_sha)
                and self._reusable(article, "tables", md_sha, self._body_sha(article)))

    def article(self, md_path: Path) -> str:
        article, md_sha = md_path.stem, sha256_file(md_path)
        if self._reusable(article, "body", md_sha):
            body = json.loads((self.dir / article / "body.json").read_text(encoding="utf-8"))
        else:
            body = self.call_stream(article, "body", md_path, load_body_stream(md_path))
        body_sha = self._body_sha(article)
        if not self._reusable(article, "tables", md_sha, body_sha):
            self.call_stream(article, "tables", md_path,
                             tables_context(body, load_tables(md_path)), body_sha)
        return article


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("md_dir")
    p.add_argument("--model", required=True, help="model config JSON (see models/)")
    p.add_argument("--articles", nargs="*", help="article ids to run (default: all .md)")
    p.add_argument("--run-id")
    p.add_argument("--runs-dir", default="../ns4kge-kg/runs")
    p.add_argument("--prompt-dir", default=str(REPO / "prompts"))
    p.add_argument("--prompt-version", default="3.0")
    p.add_argument("--parse-log", default=None, help="corpus parse_log.csv (parser per article)")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    run = Run(args)
    mds = sorted(Path(args.md_dir).glob("*.md"))
    if args.articles:
        wanted = set(args.articles)
        mds = [m for m in mds if m.stem in wanted]
        missing = wanted - {m.stem for m in mds}
        if missing:
            raise SystemExit(f"[ERROR] no .md for: {', '.join(sorted(missing))}")
    todo = [m for m in mds if not run.done(m)]
    print(f"[{run.run_id}] {len(mds)} article(s), {len(mds) - len(todo)} already done, "
          f"{len(todo)} to run")

    failed = []
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run.article, m): m.stem for m in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            art = futures[fut]
            try:
                fut.result()
                status = "[OK]   "
            except Exception as exc:
                failed.append(art)
                status = f"[ERROR] {exc} |"
            st = run.stats[art]
            total_cost = sum(x["cost_usd"] for x in run.stats.values())
            elapsed = time.monotonic() - t0
            eta = elapsed / k * (len(todo) - k)
            print(f"  {status} {art} ({k}/{len(todo)}) {st['latency_s']:.0f}s, "
                  f"{st['input_tokens'] / 1000:.0f}k in / {st['output_tokens'] / 1000:.1f}k out, "
                  f"${st['cost_usd']:.3f} | total ${total_cost:.2f}, "
                  f"elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)

    ok = len(todo) - len(failed)
    print(f"Done: {ok} ok, {len(failed)} failed. Log: {run.log_path}")
    print(f"Report: nofacts-report {run.dir}")
    if failed:
        print("Failed: " + " ".join(sorted(failed)))
        sys.exit(1)


if __name__ == "__main__":
    main()
