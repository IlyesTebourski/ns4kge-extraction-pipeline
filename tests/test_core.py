"""Offline tests (no API call). Need the ontology repository next to this one,
or NS4KGE_ONTOLOGY pointing to it."""

import json
import os
import shutil
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from rdflib import Graph
from rdflib.namespace import PROV

from no_facts_pipeline.cli.validate import run_validation
from no_facts_pipeline.core.converters import build, load_corpus
from no_facts_pipeline.core.loaders import extract_tables, load_body, load_tables
from no_facts_pipeline.core.normalize import Normalizer, format_decimal, to_proportions
from no_facts_pipeline.core.parsers import parse_json
from no_facts_pipeline.core.schema import check_body, check_tables
from no_facts_pipeline.core.uris import CORE

REPO = Path(__file__).parents[1]
FIX = REPO / "tests" / "fixtures"
ONTO = Path(os.getenv("NS4KGE_ONTOLOGY", REPO.parent / "ns4kge-ontology"))
needs_onto = pytest.mark.skipif(not (ONTO / "ontology").is_dir(), reason="ontology repo not found")


@pytest.fixture(scope="module")
def norm():
    return Normalizer(ONTO / "ontology" / "ns4kge-kge-vocab.ttl", REPO / "normalization" / "aliases.json")


def test_parse_json():
    assert parse_json('```json\n{"ok": true}\n```') == {"ok": True}
    assert parse_json('Here it is: {"a": 1} done') == {"a": 1}
    with pytest.raises(json.JSONDecodeError):
        parse_json("not json")


def test_loaders_keep_appendix_drop_references_and_label_tables():
    md = FIX / "A999.md"
    body = load_body(md)
    assert "<table" not in body and "Bordes" not in body and "Appendix A" in body
    labels = [t["label"] for t in extract_tables(md)]
    assert labels == ["Table 2", "Table 4"]


def test_scores():
    p = Normalizer.parse_score
    assert p("34.2%") == Decimal("34.2") and p("0.342±0.01") == Decimal("0.342")
    assert p("1,000") == 1000 and p("1e-4") == Decimal("0.0001") and p("5 × 10^-4") == Decimal("0.0005")
    assert p("n/a") is None
    assert format_decimal(Decimal("1E-4")) == "0.0001"
    assert to_proportions([Decimal("48.2"), Decimal("0.9")]) == [Decimal("0.482"), Decimal("0.009")]


@needs_onto
def test_normalizer(norm):
    assert norm.metric("Hits@10 (%)")[0] == "hits-10"
    assert norm.metric("Mean Reciprocal Rank")[0] == "mrr"
    assert norm.dataset("FB15k237")[0] == "fb15k-237"
    assert norm.ns_method("Unknown") is None
    assert norm.is_bounded("mrr") and not norm.is_bounded("mr")


@needs_onto
def test_build_and_validate(norm, tmp_path):
    g, report = build([FIX / "runs" / "example_v3.0"], norm, load_corpus(FIX / "corpus.csv"))
    configs = set(g.subjects(predicate=None, object=CORE.Configuration))
    assert len(configs) == 3
    assert report["counts"]["rejected:configuration-without-component"] == 1
    assert all((c, PROV.wasGeneratedBy, None) in g for c in configs)
    results = sorted(float(o) for o in g.objects(predicate=CORE.result))
    assert results == [0.451, 0.482, 3384.0]
    out = tmp_path / "kg.ttl"
    g.serialize(out, format="turtle")
    assert run_validation(out, ONTO)


@needs_onto
def test_two_runs_merge_identical_configurations(norm):
    run = FIX / "runs" / "example_v3.0"
    g, report = build([run, run], norm, load_corpus(FIX / "corpus.csv"))
    assert len(set(g.subjects(predicate=None, object=CORE.Configuration))) == 3
    assert report["counts"]["configurations-merged"] == 3


def _copy_run(tmp_path, name, edit_tables=None, md_sha="a" * 64, second_article=None):
    """Copy of the fixture run, optionally edited, under tmp_path/name."""
    src = FIX / "runs" / "example_v3.0"
    dst = tmp_path / name
    shutil.copytree(src, dst)
    logs = [json.loads(l) for l in (dst / "log.jsonl").read_text().splitlines()]
    for e in logs:
        e["input_md_sha256"] = md_sha
    if edit_tables:
        t = json.loads((dst / "A004" / "tables.json").read_text())
        edit_tables(t["Configurations"])
        (dst / "A004" / "tables.json").write_text(json.dumps(t))
    if second_article:
        shutil.copytree(dst / "A004", dst / second_article)
        b = json.loads((dst / second_article / "body.json").read_text())
        b["trainingSettings"] = {k: [] for k in b["trainingSettings"]}   # nothing reported (CQ5/CQ7)
        (dst / second_article / "body.json").write_text(json.dumps(b))
        logs += [{**e, "article_iri": second_article} for e in logs]
    (dst / "log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in logs))
    return dst


def test_schema_rejects_structurally_invalid_outputs():
    assert check_tables({}) and check_tables({"Configurations": [{"Task": "x"}]})
    assert check_tables({"Configurations": []}) == []
    assert check_body({}) and check_body(json.loads((FIX / "runs/example_v3.0/A004/body.json").read_text())) == []


@needs_onto
def test_explicit_percent_sign_is_kept(norm, tmp_path):
    def edit(rows):
        rows[0]["result"], rows[1]["result"] = "0.5%", "0.45"     # Hits@10, same table
    g, report = build([_copy_run(tmp_path, "r", edit)], norm, load_corpus(FIX / "corpus.csv"))
    results = sorted(float(o) for o in g.objects(predicate=CORE.result))
    assert results == [0.005, 0.45, 3384.0]
    assert report["counts"]["results-percent-sign"] == 1


@needs_onto
def test_parsed_documents_distinct_per_markdown(norm, tmp_path):
    runs = [_copy_run(tmp_path, "r1", md_sha="a" * 64), _copy_run(tmp_path, "r2", md_sha="b" * 64)]
    g, _ = build(runs, norm, load_corpus(FIX / "corpus.csv"))
    assert len(set(g.subjects(predicate=None, object=CORE.ParsedDocument))) == 2


@needs_onto
def test_competency_queries_answer_on_fixture(norm, tmp_path):
    def edit(rows):
        rows[0]["result"] = "51.0"
    corpus = tmp_path / "corpus.csv"
    corpus.write_text((FIX / "corpus.csv").read_text() + "A005,Second synthetic article,2018,,\n")
    g, _ = build([_copy_run(tmp_path, "r1", second_article="A005"),
                  _copy_run(tmp_path, "r2", edit)], norm, load_corpus(corpus))
    # A005 = copy of A004; r2 changes one A004 result -> divergence for CQ11 / CQ12
    g.parse(ONTO / "ontology" / "ns4kge-kge-vocab.ttl")
    # CQ8 needs a separate component evaluated only on an original benchmark.
    g.parse(data="""
        @prefix core: <https://w3id.org/ns4kge/core#> .
        @prefix kge: <https://w3id.org/ns4kge/kge#> .
        <urn:test:article> <http://purl.org/dc/terms/issued> "2016" ;
            core:proposesComponent <urn:test:model> ;
            core:evaluatesComponent <urn:test:model> ;
            core:usesDataset <https://w3id.org/ns4kge/id/dataset/fb15k> .
        <urn:test:model> a kge:KGEModel .
    """, format="turtle")
    answers = {q.stem: len(list(g.query(q.read_text(encoding="utf-8"))))
               for q in sorted((REPO / "queries").glob("cq*.rq"))}
    assert all(n > 0 for n in answers.values()), answers


def test_resume_reextracts_when_markdown_changes(tmp_path, monkeypatch):
    import no_facts_pipeline.cli.extract as ex
    calls = []

    def fake(cfg, prompt, document):
        stream = "tables" if "TABLES:" in document else "body"
        calls.append(stream)
        text = (json.dumps({"Configurations": []}) if stream == "tables"
                else (FIX / "runs/example_v3.0/A004/body.json").read_text())
        return {"text": text, "model_returned": cfg.model, "finish_reason": "end_turn",
                "refusal_category": None, "input_tokens": 1, "output_tokens": 1,
                "latency_s": 0, "sdk": "fake", "params_sent": {}}

    monkeypatch.setattr(ex, "call", fake)
    md_dir = tmp_path / "md"
    md_dir.mkdir()
    shutil.copy(FIX / "A999.md", md_dir / "A999.md")
    argv = ["x", str(md_dir), "--model", str(REPO / "models/sonnet-5-5.json"),
            "--runs-dir", str(tmp_path / "runs")]
    monkeypatch.setattr(sys, "argv", argv)
    ex.main()
    ex.main()                                      # nothing to do
    assert calls == ["body", "tables"]
    (md_dir / "A999.md").write_text((FIX / "A999.md").read_text() + "\nfixed text\n")
    ex.main()                                      # .md changed: both streams again
    assert calls == ["body", "tables", "body", "tables"]


def test_empty_tables_output_is_a_failure(tmp_path, monkeypatch):
    import no_facts_pipeline.cli.extract as ex

    def fake(cfg, prompt, document):
        text = "{}" if "TABLES:" in document else (FIX / "runs/example_v3.0/A004/body.json").read_text()
        return {"text": text, "model_returned": cfg.model, "finish_reason": "end_turn",
                "refusal_category": None, "input_tokens": 1, "output_tokens": 1,
                "latency_s": 0, "sdk": "fake", "params_sent": {}}

    monkeypatch.setattr(ex, "call", fake)
    md_dir = tmp_path / "md"
    md_dir.mkdir()
    shutil.copy(FIX / "A999.md", md_dir / "A999.md")
    monkeypatch.setattr(sys, "argv", ["x", str(md_dir), "--model", str(REPO / "models/sonnet-5-5.json"),
                                      "--runs-dir", str(tmp_path / "runs")])
    with pytest.raises(SystemExit) as exc:
        ex.main()
    assert exc.value.code == 1
    assert not (tmp_path / "runs/sonnet-5-5_v3.0/A999/tables.json").exists()


def test_body_drops_bold_references_running_headers_and_orphan_table_parts(tmp_path):
    md = tmp_path / "A998.md"
    md.write_text(
        "# My Article Title\n\nText with TransE.\n\n<thead><tr><th>x</th></tr></thead>\n\n"
        "## Conclusion\n\nDone.\n\n## **References**\n\n[1] Bordes et al. 2013.\n\n"
        "# My Article Title\n\n[2] Sun et al. 2019.\n\n## Appendix A\n\nlearning rate 0.001\n",
        encoding="utf-8")
    body = load_body(md)
    assert "Bordes" not in body and "Sun et al" not in body and "<th>" not in body
    assert "Appendix A" in body and "Done." in body


def test_tables_stream_drops_charts(tmp_path):
    import hashlib, json
    t = "<table><tr><td>{}</td></tr></table>"
    md = tmp_path / "A997.md"
    md.write_text(
        "Table 1: Results.\n" + t.format("real") + "\n\nFigure 2: Curve.\n" + t.format("curve") +
        "\n\nsome text\n\n" + t.format("chartdata") + "\n\nTable 3: Main.\n" + t.format("complex"),
        encoding="utf-8")
    idx = tmp_path / "fig.json"
    idx.write_text(json.dumps({"A997": {"md_sha256": hashlib.sha256(md.read_bytes()).hexdigest(),
                                        "chart_tables": [2, 3]}}))
    out = load_tables(md, idx)
    assert "real" in out and "complex" in out          # kept: Table label, unique despite flag
    assert "curve" not in out and "chartdata" not in out
    md.write_text("changed", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError):
        load_tables(md, idx)


def test_select_rows_top3_ties_and_one_score_per_key():
    from decimal import Decimal as D
    from no_facts_pipeline.core.converters import select_rows
    def e(kge, ns, v, metric="mrr"):
        return {"key": (kge, ns, "lp", "fb", metric, ""), "metric": metric, "value": D(v)}
    rows = [e("A", "x", "0.30"), e("A", "x", "0.35"),          # same key in two tables: keep 0.35
            e("B", "x", "0.33"), e("C", "x", "0.32"), e("D", "x", "0.32"),   # tie at rank 3
            e("E", "x", "0.10"), e("F", "y", "0.05")]          # E, F and y absent from top: keep their best
    kept = {(r["key"][0], str(r["value"])) for r in select_rows(rows, lambda m: m == "mr")}
    assert kept == {("A", "0.35"), ("B", "0.33"), ("C", "0.32"), ("D", "0.32"), ("E", "0.10"), ("F", "0.05")}
    mr = [e("A", "x", "200", "mr"), e("A", "x", "100", "mr")]   # MR: lower is better
    assert [str(r["value"]) for r in select_rows(mr, lambda m: m == "mr")] == ["100"]


def test_select_rows_extra_score_once_per_article():
    """Step 3 is over the whole article: a model kept in one group is not added again
    elsewhere; a model kept nowhere gets ONE score, where it ranks best."""
    from decimal import Decimal as D
    from no_facts_pipeline.core.converters import select_rows
    def e(kge, ds, v):
        return {"key": (kge, "x", "lp", ds, "mrr", ""), "metric": "mrr", "value": D(v)}
    rows = [e("A", "fb", "0.40"), e("B", "fb", "0.39"), e("C", "fb", "0.38"), e("D", "fb", "0.37"),
            e("E", "fb", "0.10"),
            e("D", "wn", "0.50"), e("A", "wn", "0.49"), e("B", "wn", "0.48"), e("E", "wn", "0.47"),
            e("C", "wn", "0.20")]
    kept = {(r["key"][0], r["key"][3]) for r in select_rows(rows, lambda m: m == "mr")}
    # top-3 fb: A B C; top-3 wn: D A B; C and D already kept -> not added again;
    # E kept nowhere: rank 3 (0-based) on wn beats rank 4 on fb -> one score, on wn
    assert kept == {("A", "fb"), ("B", "fb"), ("C", "fb"), ("D", "wn"), ("A", "wn"), ("B", "wn"), ("E", "wn")}


def test_body_stream_appends_hyperparameter_tables(tmp_path):
    from no_facts_pipeline.core.loaders import load_body_stream
    md = tmp_path / "A996.md"
    md.write_text("Text.\n\nTable 1: Results on FB15k.\n<table><tr><td>0.3</td></tr></table>\n\n"
                  "Table 2: Hyperparameter settings.\n<table><tr><td>lr 0.001</td></tr></table>\n",
                  encoding="utf-8")
    s = load_body_stream(md, tmp_path / "none.json")
    assert "lr 0.001" in s and "0.3</td>" not in s and "HYPERPARAMETER TABLES" in s


def test_report_grounding_flags_invented_items(tmp_path):
    from no_facts_pipeline.cli.report import Article, check_body, check_tables
    md = tmp_path / "A995.md"
    md.write_text("We train TransE with Bernoulli sampling, learning rate 0.001, code at "
                  "https://github.com/a/b.\n\nTable 1: Results on FB15k-237.\n<table><tr><th>Model</th>"
                  "<th>MRR</th></tr><tr><td>TransE</td><td>0.294</td></tr></table>\n", encoding="utf-8")
    a, todo = Article(md), []
    body = {"mentionedKGEModels": ["TransE", "RotatE"],
            "trainingSettings": {"learningRate": ["0.001", "0.5"]},
            "codeRepositories": [{"url": "https://github.com/a/b"}, {"url": "https://github.com/x/y"}]}
    c = check_body(a, body, todo, {})
    assert (c["names_grounded"], c["settings_grounded"], c["repos_grounded"]) == (1, 1, 1)
    cfgs = {"Configurations": [
        {"sourceTable": "Table 1", "Dataset": "FB15k-237", "KGEModel": "TransE", "NSMethod": "Unknown",
         "Metric": "MRR", "result": "0.2940"},
        {"sourceTable": "Table 1", "Dataset": "FB15k-237", "KGEModel": "TransE", "NSMethod": "Unknown",
         "Metric": "MRR", "result": "0.31"},
        {"sourceTable": "Table 9", "Dataset": "WN18RR", "KGEModel": "TransE", "NSMethod": "Unknown",
         "Metric": "MRR", "result": "0.294"}]}
    c, _ = check_tables(a, cfgs, todo, {})
    assert (c["value_in_cited_table"], c["table_found"], c["dataset_grounded"]) == (1, 2, 2)
    assert len(todo) == 5


def test_not_results_tables_by_caption():
    from no_facts_pipeline.core.loaders import not_results_reason as nr
    assert nr("Table 1: Statistics of the datasets.")
    assert nr("Table 5: Ablation study on WN18RR.")
    assert nr("Table 7: Best hyperparameters for benchmarks.")
    assert nr("Table 10. Training time of RotatE on five datasets.")
    assert nr("Table 2: Link prediction results on FB15k-237.") is None
    assert nr("Table 3: Link prediction results on ogbl-wikikg2; number of parameters in M.") is None
    assert nr("Table 11: Effects of batch size on FB15k-237.")
    assert nr("Table 2: Effect of evaluation protocols on recent methods: results.") is None
    assert nr("Unlabelled table 4") is None


def test_hyperparameter_tables_by_caption():
    from no_facts_pipeline.core.loaders import HYPERPARAM_CAPTION_RE as hp
    assert hp.search("Table 3: The search space of six hyper-parameters.")
    assert hp.search("Table 4: Optimal configurations for link prediction tasks.")
    assert hp.search("Table 6: Optimal Configurations")
    assert hp.search("Table 6: Experimental settings. Dim. denotes embedding dimension.")
    assert not hp.search("Table 2: Results; we follow the experimental setting of Sun et al.")
    assert not hp.search("Table 5: Link prediction results on FB15k-237.")


def test_parse_json_with_braces_in_preceding_text():
    from no_facts_pipeline.core.parsers import parse_json
    raw = 'Rows map to ModulE_{R,C} and ModulE_{H,H}.\n\n```json\n{"Configurations": [{"result": "0.3"}]}\n```'
    assert parse_json(raw) == {"Configurations": [{"result": "0.3"}]}
    raw = 'Names: ModulE_{R,C}.\n{"Configurations": []}'
    assert parse_json(raw) == {"Configurations": []}
    assert parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_with_latex_backslashes():
    from no_facts_pipeline.core.parsers import parse_json
    raw = '{"proposedNSMethods": ["$\\epsilon$-truncated uniform negative sampling"], "x": "a\\"b"}'
    d = parse_json(raw)
    assert d["proposedNSMethods"] == ["$\\epsilon$-truncated uniform negative sampling"]
    assert d["x"] == 'a"b'
    assert parse_json('{"n": "$\\\\alpha$ \\\\ \\epsilon"}') == {"n": "$\\alpha$ \\ \\epsilon"}


@needs_onto
def test_tasks_closed_list_and_inductive_task(norm, tmp_path):
    from no_facts_pipeline.core.uris import iri
    def edit(rows):
        rows[0]["Task"] = "Node Classification"                     # not in the vocabulary
        rows[1]["EvaluationSetting"] = "inductive"                  # inductive link prediction
        rows[2]["Dataset"] = "WN18RR v1"                            # inductive from the dataset name
    g, report = build([_copy_run(tmp_path, "r", edit)], norm, load_corpus(FIX / "corpus.csv"))
    tasks = sorted(str(o).rsplit("/", 1)[1] for o in g.objects(predicate=CORE.hasTask))
    assert report["counts"]["rejected:configuration-task-out-of-scope"] == 1
    assert "node-classification" not in tasks
    assert tasks.count("inductive-link-prediction") == 2
    assert (iri("task", "inductive-link-prediction"), None, None) in norm.vocab   # declared in the vocabulary


def test_optimizer_aliases(norm):
    assert norm.setting_concept("optimizer", "LBFGS")[0] == "l-bfgs"
    assert norm.setting_concept("optimizer", "AdaGrad")[0] == norm.setting_concept("optimizer", "Adagrad")[0]


def test_metrics_open_list_exclusions_and_order(norm):
    assert norm.metric("FMRR")[0] == "mrr" and norm.metric("AUPR")[0] == "auc-pr"
    assert norm.metric("ECE") is None and norm.is_excluded_metric("Brier")
    assert norm.metric("Some New Metric")[0] == "some-new-metric"     # open list: kept
    assert norm.lower_is_better("med") and not norm.lower_is_better("mrr")
    assert norm.is_bounded("auc-pr") and not norm.is_bounded("amr")


@needs_onto
def test_countries_auc_is_auc_pr(norm, tmp_path):
    def edit(rows):
        rows[3].update({"Dataset": "Countries S1", "Metric": "AUC", "KGEModel": "TransE", "result": "0.9"})
        rows[2].update({"Dataset": "Countries S2", "Metric": "AUC-ROC", "result": "0.8"})
    g, report = build([_copy_run(tmp_path, "r", edit)], norm, load_corpus(FIX / "corpus.csv"))
    metrics = {str(o).rsplit("/", 1)[1] for o in g.objects(predicate=CORE.hasMetric)}
    assert {"auc-pr", "auc"} <= metrics          # AUC -> AUC-PR, AUC-ROC kept as AUC


def test_hardware_canonical_names(norm):
    assert norm.hardware("4 Tesla V100 GPUs") == norm.hardware("NVIDIA V100") == "NVIDIA V100"
    assert norm.hardware("Nvidia Geforce GTX1080Ti GPU") == "NVIDIA GTX 1080 Ti"
    assert norm.hardware("Intel(R) Core(TM) i7-6900K") == "Intel Core i7-6900K"
    assert norm.hardware("Advanced Research Computing (ARC) cluster") == "Advanced Research Computing (ARC) cluster"


def test_dataset_aliases_and_exclusions(norm):
    assert norm.dataset("WNRR")[1] == norm.dataset("WN.")[1] == "WN18RR"
    assert norm.dataset("#FB13")[1] == "FB13" and norm.dataset("Kinships")[1] == "Kinship"
    assert norm.dataset("ICEWS14 - aware filtered")[1] == "ICEWS14"
    for junk in ("Avg.", "Dataset 2", "FB15K 10%", "ICEWS14 - unaware filtered", "Unknown"):
        assert norm.is_excluded_dataset(junk), junk
    assert norm.dataset("FB15K-237-10%")[1] == "FB15K-237-10%"           # a real subset, kept
    assert norm.dataset("FB15k-237 v1")[0] == "fb15k-237-v1"             # inductive split, kept apart


def test_component_aliases_families_and_drops(norm):
    assert norm.kge_model("Canonical Polyadic")[0] == "cp" and norm.kge_model("KBGAN") is None
    assert norm.family_of("kge-model", "minerva") == "rule-based"
    assert norm.ns_method("bern")[0] == norm.ns_method("Bernoulli trick")[0] == "bernoulli-negative-sampling"
    assert norm.family_of("ns-method", "1-n-scoring") == "non-sampling" and norm.ns_method("N3") is None


def test_loss_aliases(norm):
    c = lambda x: norm.setting_concept("loss-function", x)[0]
    assert c("hinge loss") == c("marginal loss function") == "margin-based-ranking-loss"
    assert c("self-adversarial loss") == "self-adversarial-negative-sampling-loss"
    assert c("pointwise hinge loss") == "pointwise-hinge-loss"        # pointwise != pairwise


def test_plus_variants_hyphens_and_alias_chains(norm):
    assert norm.kge_model("R-GCN+")[0] != norm.kge_model("R-GCN")[0]
    assert norm.ns_method("HaSa+")[0] != norm.ns_method("HaSa")[0]
    assert norm.dataset("FB15K+")[0] != norm.dataset("FB15K")[0]
    assert norm.ns_method("in-batch + pre-batch")[0] == norm.ns_method("in-batch+pre-batch")[0]
    assert norm.kge_model("DIST-MULT")[0] == "distmult" and norm.kge_model("KB_LRN")[0] == "kblrn"
    assert norm.kge_model("Commonsense-Aware Knowledge Embedding") is None   # alias -> CAKE -> null


def test_text_check_matching():
    from no_facts_pipeline.cli.check_text import content_window, found, url_key
    assert not found("R-GCN", "results of R-GCN+ on FB15k", "precision", False)
    assert found("R-GCN+", "results of R-GCN+ on FB15k", "precision", False)
    assert not found("FB15k", "on FB15k-237 only", "precision", True)
    assert content_window("SME (bilinear)", "| SME | linear | bilinear |")
    assert not content_window("HaSa+", "HaSa improves")                # one word: exact match only
    assert not content_window("NELL-995 V1", "FB15k-237 V1 and NELL-995-ext", True)
    assert url_key("https://github.com/x/Y.git/") == "github.com/x/y"


def test_strip_qualifiers():
    from no_facts_pipeline.core.normalize import strip_qualifiers as f
    assert f("TransR (Lin et al., 2015b)") == "TransR"
    assert f("ERAS Shimin et al. (2021)") == "ERAS"
    assert f("UltraE (q=80)") == "UltraE"
    assert f("HolE (reimplementation, dim=256)") == "HolE"
    assert f("CompGCN (ConvE)") == "CompGCN"                 # never the inner model
    assert f("Semantic Matching Energy (SME)") == "SME"      # acronym kept
    assert f("DistMult (Toutanova and Chen, 2015)") == "DistMult"
    assert f("R-GCN+") == "R-GCN+"
    assert f("(ours)") == "(ours)"


def test_percent_groups():
    from decimal import Decimal as D
    from no_facts_pipeline.core.normalize import to_proportions as f
    assert f([D("0.949"), D("0.95"), D("93.8")]) == [D("0.949"), D("0.95"), D("0.938")]
    assert f([D("0.394"), D("0.39"), D("189")]) == [D("0.394"), D("0.39"), D("1.89")]   # 1.89 rejected later
    assert f([D("80.5"), D("59.9"), D("0.3")]) == [D("0.805"), D("0.599"), D("0.003")]
    assert f([D("0.5"), D("0.4")]) == [D("0.5"), D("0.4")]
