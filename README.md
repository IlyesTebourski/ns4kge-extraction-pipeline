# NS4KGE Extraction Pipeline

LLM-assisted pipeline that extracts experimental configurations from scientific articles on negative sampling (NS) for knowledge graph embeddings (KGE), and builds the NS4KGE knowledge graph with PROV-O provenance, conforming to the NS4KGE ontology V3 (`https://w3id.org/ns4kge/core`, `https://w3id.org/ns4kge/kge`).

## Version
`v3.0.0` (ESWC 2027). Previous versions (`v1.0.x`, ISWC 2026) remain available as git tags and on Zenodo.
DOI: [10.5281/zenodo.25319165](https://doi.org/10.5281/zenodo.25319165). License: Apache-2.0.

## Contents
- `src/no_facts_pipeline/core/`: loading of parsed articles (`loaders.py`), normalisation (`normalize.py`), LLM calls (`llm.py`), JSON parsing (`parsers.py`), JSON → RDF conversion (`converters.py`).
- `src/no_facts_pipeline/cli/`: `extract`, `report`, `check_text`, `judge`, `fuse`, `build_kg`, `validate`, `query`.
- `prompts/`: versioned prompts (`body_v3.1.txt`, `tables_v3.1.txt`; earlier versions kept) and `PROMPTS_CHANGELOG.md`.
- `models/`: one JSON file per extraction model (provider, exact model id, generation parameters).
- `normalization/aliases.json`: dataset regexes, aliases of KGE models and NS methods, NS categories and KGE families.
- `data/figure_tables.json`: tables of each article that the parsing control classifies as charts converted into tables (positions only, with the SHA-256 of the `.md`); built by `scripts/figure_tables.py`.
- `scripts/dump_inputs.py`: writes, for given articles, exactly what the LLM receives and a sheet of the tables kept or removed (local check; the output contains article text).
- `queries/`: the competency questions as SPARQL files (`cq01.rq` … `cq12.rq`, numbered as in the paper).
- `gnn/`: the pipeline adapted to GNN articles (paper, Section 5): prompts (`gnn/prompts/`), text check and judge (`gnn_check.py`), conversion to RDF with the GNN module (`gnn_to_rdf.py`); the data is in `gnn/` of the KG repository.
- `tests/`: offline tests with synthetic fixtures (no API call).

The repository does not redistribute the text of the source articles.

## Pipeline
1. **Input**: articles parsed to Markdown (LlamaParse, tables as HTML), one `<ID>.md` per article, plus the corpus table (title, year, DOI, OpenAlex id). Article metadata comes from that table, never from the LLM.
2. **Two LLM streams per article**:
   - `body`: text without tables and without the reference list (appendices kept), followed by the tables whose caption announces hyperparameters → proposed / mentioned KGE models and NS methods, reported training settings, code repository;
   - `tables`: the results tables only. Removed in code before the call: tables built from charts (`data/figure_tables.json`, `loaders.is_chart`) and tables whose caption says they are not results (dataset statistics, ablations, examples, and hyperparameter / time / memory / size tables unless the caption also announces results; `loaders.not_results_reason`). Each table is headed by its label (`[Table 3]`, captions such as `TABLE IV` recognised) and caption, plus the names found by the body stream → configurations (task, dataset, metric, KGE model, NS method, evaluation setting, result, source table). Only overall scores per dataset (no per-relation or validation scores). For each (task, dataset, metric, evaluation setting) the prompt keeps the 3 best results; then every model and method with no result kept anywhere in the article gets one result, where it ranks best (a scope choice that bounds the output: not every row of every table); the conversion applies the same rule again, so the selection does not depend on the model.
3. **Conversion** (deterministic): names normalised with the SKOS vocabulary of the ontology and `aliases.json`; percentages converted to proportions per (table, bounded metric); evaluation setting: inductive when the table or the dataset name says so (`WN18RR v1`, `Wikidata5M-Ind`), otherwise transductive for link prediction; super-properties and property chains materialised; every rejected item and every unknown name written to a report.
4. **Validation**: deterministic text check of every extracted entity (`nofacts-check-text`), LLM judge of the configurations with one canary per article (`nofacts-judge`), SHACL shapes of the ontology without inference.
5. **Fusion** (`nofacts-fuse`): union of the runs, keeping the entities confirmed by the text check and the configurations confirmed by the judge.

## Setup
```bash
uv sync
```
Credentials are read from the environment or a `.env` file: `ANTHROPIC_API_KEY` (or an `ant auth login` profile), `OPENROUTER_API_KEY` for the open-weight models and the judge, or the variable named by `api_key_env` in a model file for another OpenAI-compatible server.
The ontology repository is expected next to this one (`../ns4kge-ontology`, branch `v3`), or set `NS4KGE_ONTOLOGY`.

## Usage
```bash
# 1. Extraction: one folder per run, never overwritten; relaunching the same run resumes it.
uv run nofacts-extract PATH/TO/md --model models/opus-5-5.json --runs-dir ../ns4kge-kg/runs \
    --parse-log PATH/TO/parse_log.csv --workers 4 [--articles A004 A005]

# 1b. Report, deterministic (no LLM call); several runs = comparison between models.
uv run nofacts-report ../ns4kge-kg/runs/opus-5-5_v3.1 [../ns4kge-kg/runs/gemma-4-31b_v3.1 ...] \
    [--gold PATH/TO/gold]

# 1c. Text check of the raw extractions, one table per run (deterministic, no LLM).
uv run nofacts-check-text RUN1 RUN2 RUN3 --md-dir PATH/TO/md      # -> runs/_validation/text_check/

# 1d. LLM judge of the configurations: deduplicated union of the runs, one canary per article
#     (protocol: validation/v3/judge_protocol.md of the KG repository). Resumable; --dry-run writes the prompts only.
uv run nofacts-judge RUN1 RUN2 RUN3 --md-dir PATH/TO/md --effort high   # -> runs/_validation/judge/

# 1e. Final KG: union of the runs filtered by the two validations (first run = reference for roles
#     and numeric settings), isVariantOf, SHACL, statistics.
#     The runs, the judge verdicts, the text check and the corpus table of the released graph are in
#     the KG repository (runs/, corpus/inclus_217.csv): fusing them gives the released graph.
uv run nofacts-check-text RUN1 RUN2 RUN3 --md-dir PATH/TO/md --all-articles --out runs/_kg/text_check_all
uv run nofacts-fuse RUN1 RUN2 RUN3 --text-check runs/_kg/text_check_all --judge runs/_validation/judge \
    --corpus ../ns4kge-kg/corpus/inclus_217.csv
#     -> runs/_kg/{ns4kge_kg_v3.ttl, shacl_report.ttl, stats.json, build_report.json}

# 2. Knowledge graph from one or several runs, without validation (a configuration found by several runs is one node
#    with several prov:wasGeneratedBy).
uv run nofacts-build-kg --runs ../ns4kge-kg/runs/opus-5-5_v3.1 --corpus ../ns4kge-kg/corpus/inclus_217.csv \
    --out ../ns4kge-kg/kg/ns4kge_kg.ttl

# 3. SHACL validation (exit code 1 if the graph does not conform)
uv run nofacts-validate --data ../ns4kge-kg/kg/ns4kge_kg.ttl

# 4. Competency questions
uv run nofacts-query --data ../ns4kge-kg/kg/ns4kge_kg.ttl
```

A run folder `runs/<model>_v<prompt version>/` contains:
- `run.json`: model configuration, SHA-256 of each prompt, pipeline commit;
- `log.jsonl`: one line per LLM call (also failed ones), with the model id returned by the API, finish reason, token usage, latency, parameters sent, prompt and input hashes, parser, raw output;
- `<ID>/body.json`, `<ID>/tables.json` and the raw outputs `*.raw.txt`.

`nofacts-extract` prints, for each article, its time, tokens and cost, the running total and an estimated time to completion. For Anthropic models the cost is computed from the list price in the model file (`price_usd_per_mtok`); OpenRouter returns the billed cost.

`nofacts-report` writes `report.md`, `report.json`, `articles.csv` and `to_check.csv` (in `<run>/_report/`, or `runs/_compare/<ids>/`). All its measures are computed by code from the run folder and the `.md`:
- progress, LLM time, tokens (reasoning included), cost, and their projection to the whole corpus;
- validity per call: JSON valid, schema compliant, complete / truncated, refusals, API errors;
- grounding (proxy for hallucinations): extracted score present in the table it cites, cited table among those sent, dataset and names present in the article, training values and repository URLs present in the text; every item not found is listed in `to_check.csv`;
- conversion to the KG: configurations kept, removed by the selection rule, percentages converted, settings set by default or from the dataset name, empty extractions although the article has results tables, rejections by reason, names unknown to the normalisation;
- results tables sent to the model with no configuration extracted from them;
- with several runs: agreement on the KG items (n/N runs), share supported by another run, recall relative to the consensus (items found by at least 2 runs), same configuration with different scores; with `--gold` (hand-checked outputs, same layout as a run), precision, recall and F1.

`nofacts-extract` exits with code 1 when an article fails (API error, truncated output, invalid JSON), so a partial run cannot go unnoticed.

## Runs of the released graph
The KG v3.0.0 was built from three runs with prompts v3.1: `models/opus-5-5.json` (Anthropic API), `models/deepseek-v4-pro-0813.json` and `models/gemma-4-31b.json` (OpenRouter, temperature 0, seed 0, pinned fp8 endpoints), all with low reasoning effort and a 64k-token output limit. The judge is `openai/gpt-6.2-sol` through OpenRouter, high reasoning effort, seed 0.
Their outputs, the judge verdicts and the text check are published in the KG repository (`runs/`).

## Identifiers
Instances use `https://w3id.org/ns4kge/id/<kind>/<slug>` (e.g. `id/kge-model/transe`, `id/dataset/fb15k-237`). A configuration IRI is derived from its content (`id/configuration/<article>/<hash>`), so the same configuration extracted by several runs or models gets the same IRI. Extraction activities are `id/run/<run_id>/<article>/<stream>`.

## Tests
```bash
uv run pytest
```
Synthetic fixtures only; no API call.

## Reproducibility and limitations
- Code, prompts (with hashes), model configurations and the full call log are versioned with each run. Hosted models may still change behaviour over time; the log records the model id returned by the provider.
- Current Claude models do not accept `temperature`; generation is controlled with `effort`. The parameters actually sent are recorded for every call.
- Extraction errors and omissions remain possible: the KG is not ground truth. Its quality is assessed separately (see the KG repository).
- Source articles are not redistributed; rerunning the extraction requires obtaining and parsing them.

## License
Code: Apache-2.0. Ontology and KG: CC BY 4.0 (separate repositories).
