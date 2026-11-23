import json

import pandas as pd
import pytest

from annotagent.adapters import craft, europepmc
from annotagent.eval import align, gold
from annotagent.resources import mappings

TEXT = "Mice lacking Grik2 show agenesis of the corpus callosum. The brain of mice was normal.\n"


def test_craft_load_both_formats(fixtures):
    root = fixtures / "craft"
    man = craft.manifest(root)
    assert man.loc[0, ["paper_id", "pmid", "split"]].tolist() == ["PMC1001", "111", "train"]
    valid, rejected = craft.load(root, sets=["MONDO", "UBERON"])
    assert len(valid) == 2 and len(rejected) == 1
    assert "!=" in rejected.iloc[0]["_validation_errors"]  # CRAFT text does not match offsets
    disc = valid[valid["source_entity_type"] == "MONDO"].iloc[0]
    assert disc["span_text"] == "agenesis of the corpus callosum"  # covering span of two pieces
    assert (disc["normalized_id"], disc["ontology"], disc["entity_type"]) == ("MONDO:0009022", "MONDO", "disease")
    brain = valid[valid["source_entity_type"] == "UBERON"].iloc[0]
    assert (brain["normalized_id"], brain["entity_type"], brain["span_text"]) == ("UBERON:0000955", "anatomy", "brain")
    assert brain["evidence_sentence"] == "The brain of mice was normal."


def test_class_curie():
    assert craft.class_curie("http://purl.obolibrary.org/obo/PR_P06956") == "PR:P06956"
    assert craft.class_curie("UBERON:0002435") == "UBERON:0002435"


def test_europepmc_to_contract(fixtures):
    records = {"PMC1001": json.loads((fixtures / "europepmc_sample.json").read_text())[0]}
    raw = europepmc.to_scilite_raw(records)
    assert len(raw) == 3  # one row per tag
    valid, rejected = europepmc.to_contract(records)
    assert len(valid) == 3 and rejected.empty
    gene = valid[valid["entity_type"] == "gene_protein"].iloc[0]
    assert (gene["ontology"], gene["normalized_id"], gene["section"]) == ("UniProt", "P39087", "Abstract")
    assert gene["evidence_sentence"] == "Mice lacking Grik2 show agenesis"
    rel = valid[valid["ontology"] == "MONDO"].iloc[0]
    assert rel["normalized_id"] == "MONDO:0009022" and rel["entity_type"] == "relation"


def test_curie_canonical():
    assert mappings.curie("MESH", "D010300") == "MESH:D010300"
    assert mappings.curie("GO", "GO:0005634") == "GO:0005634"
    assert mappings.curie("go", "GO:0005634") == "GO:0005634"
    assert mappings.curie("UniProt", "Q66810") == "UniProtKB:Q66810"
    assert mappings.curie("NCBITaxon", "10090") == "NCBITaxon:10090"
    assert mappings.curie("MONDO", "") == ""


def test_mapping_loaders(tmp_path):
    sssom = tmp_path / "m.sssom.tsv"
    sssom.write_text("# curie_map:\nsubject_id\tsubject_label\tpredicate_id\tobject_id\n"
                     "MONDO:1\td\tskos:exactMatch\tmesh:D1\nMONDO:2\td\tskos:broadMatch\tmesh:D2\n")
    assert mappings.load_mondo_sssom(sssom) == {"MESH:D1": {"MONDO:1"}}
    pro = tmp_path / "promapping.txt"
    pro.write_text("PR:000008241\tMGI:95815\tis_a\nPR:000008241\tUniProtKB:P39087\tis_a\nPR:9\tX:1\tother\n")
    mgi = tmp_path / "mgi.rpt"
    mgi.write_text("MGI:95815\tGrik2\tO\tname\t1\t10\tGene\t\t14806\n" "MGI:1\tOld\tW\twithdrawn\t\t\t\t\t99\n")
    xwalk = mappings.Crosswalk(to_mondo={}, to_pr=mappings.load_promapping(pro), gene_bridge=mappings.load_mgi_entrez(mgi))
    assert xwalk.map("NCBIGene:14806", "PR") == {"PR:000008241"}  # via MGI bridge
    assert xwalk.map("UniProtKB:P39087", "PR") == {"PR:000008241", "PR:P39087"}
    assert xwalk.map("NCBIGene:99", "PR") == set()  # withdrawn MGI marker ignored
    assert xwalk.map("GO:1", "GO") == {"GO:1"}


def _row(span, evidence, **kw):
    base = {"paper_id": "PMC1001", "section": "", "span_text": span, "char_start": "", "char_end": "",
            "entity_type": "organism", "normalized_id": "", "ontology": "", "confidence": "",
            "evidence_sentence": evidence, "source": "x", "source_version": "", "source_entity_type": "",
            "normalized_label": ""}
    return {**base, **kw}


def test_align_uses_context():
    preds = pd.DataFrame([
        _row("mice", "The brain of mice was normal."),
        _row("Mice", "Mice lacking Grik2 show"),
        _row("zebrafish", "zebrafish were used"),
        _row("mice", "x", paper_id="PMC9"),
    ])
    aligned, unaligned = align.align(preds, {"PMC1001": TEXT})
    starts = dict(zip(aligned["evidence_sentence"], aligned["ref_start"]))
    assert starts["The brain of mice was normal."] == TEXT.index("of mice") + 3
    assert starts["Mice lacking Grik2 show"] == 0
    assert sorted(unaligned[align.ALIGNMENT_REASON_COL]) == ["paper_not_in_reference", "span_not_found"]


def test_score_source_levels():
    s = TEXT.index("Grik2")
    a = TEXT.index("agenesis")
    gold_df = pd.DataFrame([
        {"paper_id": "PMC1001", "char_start": str(s), "char_end": str(s + 5), "ontology": "PR",
         "normalized_id": "PR:000008241"},
        {"paper_id": "PMC1001", "char_start": str(a), "char_end": str(a + 31), "ontology": "MONDO",
         "normalized_id": "MONDO:0009022"},
    ])
    aligned = pd.DataFrame([
        # gene: exact span, right ID via the crosswalk
        {"paper_id": "PMC1001", "ref_start": s, "ref_end": s + 5, "entity_type": "gene_protein",
         "ontology": "NCBIGene", "normalized_id": "14806"},
        # disease: overlapping (not exact) span, right ID
        {"paper_id": "PMC1001", "ref_start": a, "ref_end": a + 8, "entity_type": "disease",
         "ontology": "MESH", "normalized_id": "D1"},
        # disease with no MONDO mapping: relevant but unmapped
        {"paper_id": "PMC1001", "ref_start": 0, "ref_end": 4, "entity_type": "disease",
         "ontology": "MESH", "normalized_id": "D2"},
        # relation rows are ignored
        {"paper_id": "PMC1001", "ref_start": 0, "ref_end": 50, "entity_type": "relation",
         "ontology": "MONDO", "normalized_id": "MONDO:0009022"},
    ])
    xwalk = mappings.Crosswalk(to_mondo={"MESH:D1": {"MONDO:0009022"}}, to_pr={"MGI:95815": {"PR:000008241"}},
                               gene_bridge={"NCBIGene:14806": {"MGI:95815"}})
    out = gold.score_source(gold_df, aligned, xwalk, papers={"PMC1001"}).set_index("ontology")
    pr, mondo = out.loc["PR"], out.loc["MONDO"]
    assert (pr["strict_p"], pr["strict_r"], pr["concept_f1"]) == (1.0, 1.0, 1.0)
    assert (mondo["relevant"], mondo["mapped"]) == (2, 1)
    assert mondo["span_p"] == 0.5 and mondo["lenient_p"] == 1.0 and mondo["strict_r"] == 0.0
    assert out.loc["ALL", "gold_mentions"] == 2


def test_gold_restricted_to_covered_papers():
    gold_df = pd.DataFrame([{"paper_id": "PMC1", "char_start": "0", "char_end": "4", "ontology": "GO",
                             "normalized_id": "GO:1"}])
    empty = pd.DataFrame(columns=["paper_id", "ref_start", "ref_end", "entity_type", "ontology", "normalized_id"])
    out = gold.score_source(gold_df, empty, mappings.Crosswalk(), papers={"PMC2"})
    assert out.loc[0, "gold_mentions"] == 0 and out.loc[0, "ontology"] == "ALL"
