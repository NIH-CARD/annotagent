import pandas as pd
import pytest

from annotagent.linking import lexical, llm, score, stages, tasks
from annotagent.resources import mappings, ontology

OBO = """format-version: 1.2
data-version: test/2026-01-01

[Term]
id: MONDO:0005180
name: Parkinson disease
def: "A neurodegenerative disease." [PMID:1]
synonym: "Parkinson's disease" EXACT []
synonym: "PD" RELATED []
is_a: MONDO:0005071 ! nervous system disorder

[Term]
id: MONDO:0005071
name: nervous system disorder
synonym: "neurological disorders" EXACT []

[Term]
id: MONDO:0000001
name: old term
is_obsolete: true
replaced_by: MONDO:0005180

[Term]
id: MONDO:0009999
name: interleukin-6 deficiency
alt_id: MONDO:0001111
is_a: MONDO:0005071

[Term]
id: GO:0000001
name: not mondo

[Typedef]
id: part_of
name: part of
"""


@pytest.fixture
def mondo(tmp_path):
    path = tmp_path / "mondo.obo"
    path.write_text(OBO)
    counts = ontology.build_from_obo("MONDO", path)
    assert counts == {"terms": 3, "names": 6, "obsolete": 1, "redirects": 2}
    return ontology.load("MONDO")


def test_obo_tables(mondo):
    assert mondo.current("MONDO:0000001") == "MONDO:0005180"
    assert mondo.current("MONDO:0001111") == "MONDO:0009999"
    assert mondo.ancestors("MONDO:0005180") == {"MONDO:0005071"}
    assert set(mondo.names["scope"]) == {"label", "exact", "related"}
    assert "GO:0000001" not in set(mondo.terms["curie"])  # other prefixes ignored
    assert (ontology.ontology_dir("MONDO") / "version.txt").read_text().strip() == "test/2026-01-01"


def _task(rows):
    base = {"corpus": "gp2", "paper_id": "PMC1", "context": "", "entity_type": "disease", "target": "MONDO",
            "n_occurrences": 1, "stratum": "other", "long_form": ""}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_normalizers():
    assert lexical.norm_punct("IL-6") == lexical.norm_punct("IL 6") == "il 6"
    assert lexical.norm_punct("TNF-α") == "tnf alpha"
    assert lexical.norm_punct("Parkinson's disease") == "parkinson disease"
    assert lexical.norm_singular("neurological disorders") == "neurological disorder"
    assert lexical.norm_bag("disease Parkinson") == lexical.norm_bag("Parkinson disease")


def test_exact_and_sieve(mondo):
    idx = {"MONDO": lexical.NameIndex(mondo)}
    task = _task([
        {"mention_id": "a", "span_text": "parkinson DISEASE", "gold_ids": "MONDO:0005180"},
        {"mention_id": "b", "span_text": "Interleukin 6 deficiency", "gold_ids": "MONDO:0009999"},
        {"mention_id": "c", "span_text": "PaD", "gold_ids": "MONDO:0005180"},
        {"mention_id": "d", "span_text": "neurological disorder", "gold_ids": "MONDO:0005071"},
    ])
    exact = lexical.link_exact(task, idx)
    assert exact.groupby("mention_id")["curie"].first().to_dict() == {"a": "MONDO:0005180"}
    texts = {"PMC1": "Patients with Parkinson disease (PaD) were studied."}
    sieve = lexical.link_sieve(task, idx, texts).drop_duplicates("mention_id").set_index("mention_id")
    assert sieve.loc["b", ["curie", "pass"]].tolist() == ["MONDO:0009999", "punct"]
    assert sieve.loc["c", ["curie", "pass"]].tolist() == ["MONDO:0005180", "abbrev+exact"]
    assert sieve.loc["d", ["curie", "pass"]].tolist() == ["MONDO:0005071", "singular"]


def test_gene_mapper_and_gp2_task():
    hgnc_df = pd.DataFrame([{"hgnc_id": "HGNC:4441", "symbol": "GP2", "name": "glycoprotein 2", "status": "Approved",
                             "alias_symbol": "", "prev_symbol": "", "entrez_id": "2813", "uniprot_ids": "P55259"}])
    genes = tasks.GeneMapper(hgnc_df)
    assert genes.map("UniProtKB:P55259") == genes.map("NCBIGene:2813") == genes.map("HGNC:GP2") == {"HGNC:4441"}
    assert genes.map("UniProtKB:Q66810") == set()
    review = pd.DataFrame([
        {"paper_id": "PMC1", "source": "pubtator3", "span_text": "GP2", "entity_type": "gene_protein",
         "normalized_id": "2813", "ontology": "NCBIGene", "final_verdict": "ok", "final_issue": "",
         "review_suggested_id": "", "example_context": "the GP2 gene", "n_occurrences": "3"},
        {"paper_id": "PMC1", "source": "scilite", "span_text": "PD", "entity_type": "disease",
         "normalized_id": "C5202921", "ontology": "UMLS", "final_verdict": "wrong", "final_issue": "wrong_id",
         "review_suggested_id": "MESH:D010300", "example_context": "PD risk", "n_occurrences": "1"},
        {"paper_id": "PMC1", "source": "scilite", "span_text": "GP2", "entity_type": "gene_protein",
         "normalized_id": "Q66810", "ontology": "UniProt", "final_verdict": "wrong", "final_issue": "wrong_type",
         "review_suggested_id": "", "example_context": "GP2 consortium", "n_occurrences": "1"},
        {"paper_id": "PMC1", "source": "scilite", "span_text": "rs123", "entity_type": "variant",
         "normalized_id": "rs123", "ontology": "dbSNP", "final_verdict": "ok", "final_issue": "",
         "review_suggested_id": "", "example_context": "", "n_occurrences": "1"},
    ])
    xwalk = mappings.Crosswalk(to_mondo={"MESH:D010300": {"MONDO:0005180"}})
    task, rejected = tasks.gp2_task(review, genes, xwalk, {}, {"GP2"})
    by_span = task.set_index("span_text")
    assert by_span.loc["GP2", ["target", "gold_ids", "stratum", "n_occurrences"]].tolist() == [
        "HGNC", "HGNC:4441", "resource_collision", 3]
    assert by_span.loc["PD", "gold_ids"] == "MONDO:0005180"
    assert len(rejected) == 2 and rejected["_validation_errors"].str.contains("no gold ID|no target").all()

    # gp2_full: recall gold over the same paper (see annotagent.eval.blind)
    gold = pd.DataFrame([
        {"paper_id": "PMC1", "span_norm": "pd", "entity_type": "disease", "span_text": "PD",
         "gold_ids": "MESH:D010300", "n_occurrences": "4", "tools_any_overlap": "True"},
        {"paper_id": "PMC1", "span_norm": "early-onset pd", "entity_type": "disease", "span_text": "early-onset PD",
         "gold_ids": "MONDO:0000001", "n_occurrences": "2", "tools_any_overlap": "False"},  # obsolete -> redirected
        {"paper_id": "PMC1", "span_norm": "tremor", "entity_type": "disease", "span_text": "tremor",
         "gold_ids": "", "n_occurrences": "1", "tools_any_overlap": "False"},  # no MONDO term
        {"paper_id": "PMC1", "span_norm": "gp2", "entity_type": "resource", "span_text": "GP2",
         "gold_ids": "resource:GP2", "n_occurrences": "9", "tools_any_overlap": "False"},  # no target ontology
    ])
    full, rej = tasks.gp2_full_task(task, gold, {("PMC1", "early-onset pd"): "with early-onset PD"},
                                    {"MONDO": {"MONDO:0005180"}}, {"MONDO": {"MONDO:0000001": "MONDO:0005180"}})
    f = full.set_index("span_text")
    assert f.loc["PD", "mention_id"] == by_span.loc["PD", "mention_id"]  # reused row keeps source predictions
    assert f.loc["PD", ["stratum", "corpus", "n_occurrences"]].tolist() == ["tool_found", "gp2_full", "4"]
    assert f.loc["early-onset PD", ["gold_ids", "stratum", "context"]].tolist() == [
        "MONDO:0005180", "tool_missed", "with early-onset PD"]
    assert rej["span_text"].tolist() == ["tremor"] and "GP2" not in f.index


def test_mention_outcomes_and_summary(mondo):
    task = _task([
        {"mention_id": "a", "span_text": "Parkinson disease", "gold_ids": "MONDO:0005180"},
        {"mention_id": "b", "span_text": "PD", "gold_ids": "MONDO:0005180"},
        {"mention_id": "c", "span_text": "brain disease", "gold_ids": "MONDO:0005180"},
    ])
    preds = pd.DataFrame([
        {"mention_id": "a", "rank": "1", "curie": "MONDO:0005180"},
        {"mention_id": "b", "rank": "1", "curie": "MONDO:0005071"},  # parent of gold
        {"mention_id": "b", "rank": "2", "curie": "MONDO:0005180"},
    ])
    task["lexical"] = score.lexical_stratum(task, {"MONDO": mondo})
    assert task["lexical"].tolist() == ["in_dictionary", "in_dictionary", "not_in_dictionary"]
    out = score.mention_outcomes(task, preds, {"MONDO": mondo}).set_index("mention_id")
    assert out.loc["a", "acc1"] and not out.loc["b", "acc1"] and out.loc["b", "r5"] and out.loc["b", "acc1_hier"]
    assert not out.loc["c", "has_pred"]
    summ = score.summarize({"m": out.reset_index()})
    row = summ[(summ["target"] == "MONDO") & (summ["stratum_type"] == "all")].iloc[0]
    assert (row["n"], row["coverage"], row["acc1"]) == (3, round(2 / 3, 4), round(1 / 3, 4))


def test_llm_prompts_and_parsing():
    msgs = llm.rerank_prompt("PD", "PD patients", "MONDO", [
        {"curie": "MONDO:0005180", "label": "Parkinson disease", "synonyms": ["PD"], "definition": "x"}])
    assert "1. Parkinson disease [MONDO:0005180]" in msgs[1]["content"] and "0. none of these" in msgs[1]["content"]
    assert llm.parse_json_field('{"choice": 2}', "choice") == 2
    assert llm.parse_json_field('{"name": "Parkinson disease"', "name") == "Parkinson disease"
    assert llm.parse_json_field("garbage", "name") is None


def test_build_candidates(tmp_path):
    pdir = tmp_path / "data" / "linking" / "predictions" / "gp2"
    pdir.mkdir(parents=True)
    pd.DataFrame([{"mention_id": "a", "method": "sapbert_abbrev", "rank": 1, "curie": "X:1", "score": 1, "pass": ""},
                  {"mention_id": "a", "method": "sapbert_abbrev", "rank": 2, "curie": "X:2", "score": 1, "pass": ""}]
                 ).to_csv(pdir / "sapbert_abbrev.tsv", sep="\t", index=False)
    pd.DataFrame([{"mention_id": "a", "method": "sieve", "rank": 1, "curie": "X:3", "score": 1, "pass": "exact"},
                  {"mention_id": "a", "method": "sieve", "rank": 2, "curie": "X:1", "score": 1, "pass": "exact"}]
                 ).to_csv(pdir / "sieve.tsv", sep="\t", index=False)
    cands = stages.build_candidates("gp2")
    assert cands["curie"].tolist() == ["X:1", "X:3", "X:2"]  # interleaved by rank, duplicates dropped
