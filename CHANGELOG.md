# Changelog

## Unreleased (v3 post-processing, 2026-12-14)

Normalisation (`normalization/aliases.json`, `core/normalize.py`, `core/converters.py`), shared by the three runs:
- Tasks: closed list of six (link prediction, triple classification, relation prediction, entity alignment, inductive link prediction, inductive relation prediction); other tasks are rejected. Inductive is a task (from the table or the dataset name), no longer an evaluation setting.
- Metrics: open list; calibration metrics (ECE, NLL, Brier) excluded; plain AUC on Countries read as AUC-PR; lower-is-better metrics (MR, MedR, AMR) taken from the vocabulary.
- Datasets: regex table with exclusions (averages, "Unknown", noisy variants "X 10%", "unaware filtered" protocol); time-aware filtering kept as the base dataset.
- Hardware (regex to a canonical device), optimizers (full names to acronyms), losses (72 aliases into families: margin-based ranking, self-adversarial NS, cross-entropy, BCE, logistic, NLL, MSE).
- NS methods (aliases, seven categories incl. non-sampling) and KGE models (aliases, five families incl. rule- and path-based; NS methods given as models dropped).
- `scripts/find_acronyms.py`: full name -> acronym aliases found in the articles ("Full Name (ACR)"), with a guard against generic names.
- `slug()` keeps a trailing "+" (HaSa+ != HaSa, FB15K+ != FB15K) and turns it into "-plus"; alias chains are resolved to their end (a chain reaching null is null); names that differ from a known one only by hyphens are mapped to it.
- Bug fix: bounded metrics read only from the bounded-metric collection.

Validation:
- `nofacts-check-text`: deterministic text check of every raw extracted item (precision with strict match and a composite-label window, wrong type, abstentions, context-supported items), pooled relative recall over the runs, candidates missed by all runs, code repositories checked by URL.
- `nofacts-judge`: LLM judge of the configurations on the deduplicated union of the runs (blind to the extractor), with one canary per article, three verdicts (supported / contradicted / unverifiable), resumable, retries on rate limits.
- `data/calibration_articles.txt`: the ten development articles (five calibration articles and the five-article V3 pilot), excluded from every measure.

Final KG (`nofacts-fuse`, `cli/fuse.py`):
- union of the three runs, filtered by the two validations: configurations confirmed by the judge (contradicted and unverifiable removed, no top-3 selection: `build(..., select=False)`), body items confirmed by the text check (`nofacts-check-text --all-articles`, development articles included);
- role of a component (proposed / mentioned): first run (Opus) if it has the item, else the role the other runs agree on, else mentioned; numeric training settings from the first run only;
- `isVariantOf`: `<known component>-<qualifier>` (known = with a family or in two articles or more; generic suffixes such as "sampling" excluded);
- SHACL validation, `stats.json` (components, variants, families, configurations per number of runs, cleaning counts), `build_report.json`.
- `cli/judge.py`: `row_key()` shared with the fusion.

Cleaning of components and scores (after review of the final KG):
- `strip_qualifiers()`: component names lose citations ("TransR (Lin et al., 2015b)") and parentheses or brackets holding a setting, a version or an inner part ("UltraE (q=80)", "HolE (base)", "PathG-RNN [3 hop]"); an acronym in parentheses is kept ("Semantic Matching Energy (SME)"). NS names lose a trailing "method / strategy / technique / approach".
- 83 null aliases curated by hand from the one-article names: ablation rows, ensemble weightings, attacks, distillation methods, losses, placeholders ("Our Methods"), NS methods given as models; a few merges (DistMul, MuRE/MuRP d=..., HolEX variants, RGCN).
- Compact (hyphen-free) lookup resolves through the aliases (RGCN and R-GCN are one model).
- Bug fix, percentages: a value above 1 of a bounded metric is a percentage; a value of at most 1 only when at least half of the group (table, metric) exceeds 1, values above 100 aside. The former rule (any value > 1 converts the group) divided 0.949 by 100 in A102 and A043.
- `isVariantOf` also links <method>-<model with a family> (LiftNet-TransE), with guards (one-word bases, not GCN/MLP/GAT, not "self-<base>", not "<base> model").
- `nofacts-fuse` recomputes the judge keys with the aliases frozen next to the verdicts (`aliases_at_judge.json`, `Normalizer(legacy=True)`).
- Text check: the window for composite names now requires the words in the same order within 150 characters (was: any order, 300 characters around the first word); precision changes by at most 2.6 points.
- `queries/cq05.rq`: counted no missing parameter (BIND inside OPTIONAL); rewritten with EXISTS.

Tests: 34 (normalisation rules, matching rules of the text check, qualifiers, percentage groups).
