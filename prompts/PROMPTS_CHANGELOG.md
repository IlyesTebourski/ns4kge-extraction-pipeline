# Prompts changelog

One entry per prompt version. Prompt files are `<stream>_v<version>.txt`; a run records
the SHA-256 of each prompt in `run.json` and in every log line.

## 3.1 (2026-12-10, after the 5-article pilot)

**tables_v3.1**
- Selection step 3 is over the whole article: a model or method with no score kept
  anywhere gets ONE extra score (where it ranks closest to the top), not one per
  (task, dataset, metric, setting). In v3.0 this step, read per group, kept almost every
  row of comparison tables (DeepSeek: 639 configurations, 62k output tokens on A166).
- A results table with no NS method still gives rows (`NSMethod` "Unknown"); an empty
  list only if there is no results table (Sonnet returned `[]` on A166 and A253).
- Only overall scores per dataset: per-relation / relation-category / head-tail results
  and validation-set scores are skipped.
- `EvaluationSetting`: "inductive" also when the dataset name says so; null otherwise,
  and the code uses transductive (default for link prediction).

**body_v3.1**: identical to body_v3.0 (version bumped with the tables prompt).

## 3.0 (2026-12-09, V3 / ESWC 2027)

From `prompt1_no_results.txt` / `prompt2_tab.txt` (V2, ISWC 2026), kept in git history.

**body_v3.0** (text without tables or reference list; appendices now kept)
- Title and year removed: taken from the corpus metadata table, not from the LLM.
- `proposedNSMethods` / `proposedKGEModels` are lists (an article may propose several).
- Training settings: every stated value as a list (no association with configurations);
  added `epochs`, `batchSize`, `embeddingDimension`; only experiments of the article itself;
  final values if given, else the search grid; `nsRatio` = negatives per positive only.
- New: official code repository URLs with their context sentence.
- `Experimentation` / `TrainingProtocol` wrappers removed (ontology V3).

**tables_v3.0** (tables only, each headed by its label and caption)
- Same row selection as V2 (top 3 per combination + best of every model / method),
  now per (task, dataset, metric, evaluation setting).
- New fields: `sourceTable` (bracketed label) and `EvaluationSetting` (transductive / inductive).
- `result` copied as written, as a string; percentage conversion moved to code
  (bounded metrics only, per table and metric).
- Tables built from figures and explicitly raw results are skipped.

### 3.0, revised before the pilot (2026-12-10, no run made with the earlier text)
**tables_v3.0**
- Ranking over all the results tables of the article, one score per combination
  (best one, with its source table), ties with the 3rd kept, worked example on two tables.
- `EvaluationSetting`, baseline NS method and split of compound names only from what the
  table, its headers or its caption show (the stream does not see the article text).
- `result`: "%" appended when the header or caption gives the unit as percent.
- Chart tables and tables that are not results by their caption (statistics, ablations, examples,
  hyperparameters, time / memory / size) are now removed in code; the prompt only asks to skip
  the remaining ones.
**body_v3.0**
- Hyperparameter tables appended after the text (`HYPERPARAMETER TABLES`).
- Final value vs search grid decided per parameter and per experiment, then united.

