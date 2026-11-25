import json

import pandas as pd

from annotagent.eval import blind

TEXT = ("## Title\nGP2: the Global Parkinson's Genetics Program\n\n"
        "## Methods\nLRRK2 carriers with early-onset PD were genotyped on the NeuroBooster Array.\n\n"
        "## Results\nPatients with Parkinson's disease had GBA1 variants. AMP-PD data were used.\n")


def _review_row(**kw):
    base = {"paper_id": "P1", "item_id": "x", "source": "pubtator3", "span_text": "", "entity_type": "",
            "normalized_id": "", "ontology": "", "n_occurrences": "1", "example_context": "",
            "review_suggested_id": "", "final_verdict": "ok", "final_issue": "none", "final_suggested_type": ""}
    return {**base, **kw}


REVIEW = pd.DataFrame([
    # the GP2 program tagged as a gene: re-typed to resource by the review
    _review_row(span_text="GP2", entity_type="gene_protein", normalized_id="2813", final_verdict="wrong",
                final_issue="wrong_type", final_suggested_type="resource"),
    # a fragment of a resource long form, re-typed: dropped unless the blind annotator found it
    _review_row(span_text="Parkinson's", entity_type="disease", final_verdict="wrong", final_issue="wrong_type",
                final_suggested_type="resource"),
    _review_row(span_text="LRRK2", entity_type="gene_protein", normalized_id="HGNC:18618"),
    _review_row(span_text="LRRK2", entity_type="gene_protein", source="scilite", normalized_id="HGNC:18618"),
    _review_row(span_text="Patients", entity_type="organism", normalized_id="9606"),  # person word: not gold
    _review_row(span_text="PD", entity_type="disease", source="scilite", normalized_id="MONDO:0005180"),
    _review_row(span_text="Parkinson's disease", entity_type="disease", source="scilite", normalized_id="MONDO:0005180"),
])


def test_chunk_texts_keeps_sections_and_text():
    work = blind.chunk_texts({"P1": TEXT * 3, "P2": TEXT}, max_chars=300)
    by = {}
    for w in work:
        assert w["text"].startswith("## ")
        by.setdefault(w["paper_id"], []).append(w)
    assert "".join(w["text"] for w in by["P1"]) == TEXT * 3
    assert len(by["P1"]) > 1 and len(by["P2"]) == 1
    assert {w["n_chunks"] for w in by["P1"]} == {len(by["P1"])}


def test_load_annotations_rejects_bad_rows_and_foreign_files(tmp_path):
    (tmp_path / "c").mkdir()
    (tmp_path / "a").mkdir()
    for k in (0, 1):
        (tmp_path / "c" / f"P1.part{k}.txt").write_text(TEXT)
    good = {"paper_id": "P1", "chunk": 0, "entities": [
        {"span_text": "GP2", "entity_type": "resource", "normalized_id": "resource:GP2", "n_occurrences": 1},
        {"span_text": "NeuroBooster  Array", "entity_type": "resource", "n_occurrences": 1},  # whitespace differs
        *({"span_text": s, "entity_type": "disease"} for s in ("early-onset PD", "Parkinson's disease")),
        *({"span_text": s, "entity_type": "resource"} for s in ("AMP-PD", "Global Parkinson's Genetics Program")),
        *({"span_text": s, "entity_type": "gene_protein"} for s in ("GBA1", "LRRK2")),
        {"span_text": "kinase", "entity_type": "molecular_function"},  # not in the text
        {"span_text": "LRRK2", "entity_type": "gene"},  # unknown type
    ]}
    (tmp_path / "a" / "P1.part0.json").write_text(json.dumps(good))
    (tmp_path / "a" / "P1.part1.json").write_text(json.dumps({**good, "chunk": 0}))  # another chunk's output
    rows, rejected, problems = blind.load_annotations(
        [{"paper_id": "P1", "chunk": 0}, {"paper_id": "P1", "chunk": 1}], tmp_path / "a", tmp_path / "c")
    assert rows["span_text"].tolist()[:2] == ["GP2", "NeuroBooster  Array"] and len(rows) == 8
    assert len(rejected) == 2 and rejected["_validation_errors"].str.len().gt(0).all()
    assert len(problems) == 1 and "P1#1" in problems[0]


def _items():
    rows = pd.DataFrame([
        {"paper_id": "P1", "chunk": "0", "span_text": "GP2", "entity_type": "resource",
         "normalized_id": "resource:GP2", "n_occurrences": "3", "example_context": ""},
        {"paper_id": "P1", "chunk": "1", "span_text": "GP2", "entity_type": "resource",
         "normalized_id": "resource:GP2", "n_occurrences": "2", "example_context": ""},
        {"paper_id": "P1", "chunk": "0", "span_text": "LRRK2", "entity_type": "gene_protein",
         "normalized_id": "HGNC:18618", "n_occurrences": "1", "example_context": ""},
        {"paper_id": "P1", "chunk": "0", "span_text": "early-onset PD", "entity_type": "disease",
         "normalized_id": "MONDO:0005180", "n_occurrences": "1", "example_context": ""},
        {"paper_id": "P1", "chunk": "0", "span_text": "LRRK2-associated Parkinson's disease", "entity_type": "disease",
         "normalized_id": "MONDO:0005180", "n_occurrences": "1", "example_context": ""},
        {"paper_id": "P1", "chunk": "0", "span_text": "NeuroBooster Array", "entity_type": "resource",
         "normalized_id": "", "n_occurrences": "1", "example_context": ""},
    ])
    return blind.merge_items(rows)


def test_gp2_gold_and_recall():
    items = _items()
    assert items.loc[items["span_norm"] == "gp2", "n_occurrences"].item() == 5
    review = blind.tool_gold(REVIEW)
    assert review.loc[review["span_text"] == "Patients", "gold_type"].item() == ""
    cand = blind.candidates(items, review)
    # GP2-as-resource and LRRK2 are covered by reviewed tool items; the rest need verification
    assert sorted(cand["span_norm"]) == ["early-onset pd", "lrrk2-associated parkinson's disease", "neurobooster array"]
    assert cand["cand_id"].tolist() == ["c00000", "c00001", "c00002"]
    checks = pd.DataFrame([
        {"cand_id": "c00000", "verdict": "ok", "issue": "none", "final_type": "disease", "final_id": "MONDO:0005180"},
        {"cand_id": "c00001", "verdict": "ok", "issue": "none", "final_type": "disease", "final_id": "MONDO:0005180"},
        {"cand_id": "c00002", "verdict": "suspicious", "issue": "other", "final_type": "resource", "final_id": ""},
    ])
    gold = blind.build_gold(items, cand.merge(checks, on="cand_id"), review)
    keys = set(zip(gold["span_norm"], gold["entity_type"]))
    assert ("gp2", "resource") in keys  # re-typed and confirmed by the blind annotator
    assert ("parkinson's", "resource") not in keys  # re-typed fragment, not confirmed
    assert ("neurobooster array", "resource") not in keys  # suspicious is excluded
    assert ("early-onset pd", "disease") in keys and ("patients", "organism") not in keys
    hits = blind.add_hits(gold, review, items, fulltext_papers={"P1"}).set_index(["span_norm", "entity_type"])
    assert not hits.loc[("gp2", "resource"), "tools_any"]  # the tools only ever called GP2 a gene
    assert hits.loc[("lrrk2", "gene_protein"), "scilite"] and hits.loc[("lrrk2", "gene_protein"), "pubtator3"]
    lpd = hits.loc[("lrrk2-associated parkinson's disease", "disease")]
    assert not lpd["scilite"] and lpd["scilite_overlap"]  # SciLite's "Parkinson's disease" sits inside it
    assert not hits.loc[("early-onset pd", "disease"), "scilite_overlap"]  # 2-letter "PD" is too short to count
    summary = blind.recall_summary(hits.reset_index()).set_index(["subset", "entity_type"])
    assert summary.loc[("all papers", "ALL"), "n_items"] == len(gold)
    assert summary.loc[("all papers", "ALL"), "blind_on_tool_gold"] == 0.5  # found GP2 and LRRK2, not PD forms
    assert blind.top_misses(hits.reset_index())["span_norm"].tolist()[0] == "gp2"
