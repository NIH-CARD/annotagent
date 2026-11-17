import pandas as pd

from annotagent.audit.acronym_collisions import find_collisions
from annotagent.corpus import build_manifest
from annotagent.eval import sampler, score
from annotagent.resources.hgnc import build_index

HGNC = pd.DataFrame([
    {"hgnc_id": "HGNC:4441", "symbol": "GP2", "name": "glycoprotein 2", "status": "Approved",
     "alias_symbol": "", "prev_symbol": "", "entrez_id": "2813", "uniprot_ids": "P55259"},
    {"hgnc_id": "HGNC:18618", "symbol": "LRRK2", "name": "leucine rich repeat kinase 2", "status": "Approved",
     "alias_symbol": "PARK8", "prev_symbol": "", "entrez_id": "120892", "uniprot_ids": "Q5S007"},
    {"hgnc_id": "HGNC:1", "symbol": "AAA1", "name": "gene one", "status": "Approved",
     "alias_symbol": "AMB", "prev_symbol": "", "entrez_id": "1", "uniprot_ids": ""},
    {"hgnc_id": "HGNC:2", "symbol": "BBB2", "name": "gene two", "status": "Approved",
     "alias_symbol": "", "prev_symbol": "AMB", "entrez_id": "2", "uniprot_ids": ""},
])
RESOURCES = {"GP2": "Global Parkinson's Genetics Program", "PPMI": "Parkinson's Progression Markers Initiative"}


def _contract(rows):
    base = dict(section="Methods", normalized_id="X", ontology="UniProt", evidence_sentence="ctx",
                source="scilite", normalized_label="", entity_type="gene_protein")
    return pd.DataFrame([{**base, **r} for r in rows])


def test_strata():
    idx = build_index(HGNC)
    assert sampler.assign_stratum("GP2", RESOURCES, idx) == "resource_collision"
    assert sampler.assign_stratum("AMB", RESOURCES, idx) == "hgnc_ambiguous"
    assert sampler.assign_stratum("PARK8", RESOURCES, idx) == "hgnc_unambiguous"
    assert sampler.assign_stratum("alpha-synuclein", RESOURCES, idx) == "no_hgnc_match"


def test_sheet_collapses_per_paper_and_keeps_all():
    ann = _contract([
        {"paper_id": "PMC1", "span_text": "GP2"}, {"paper_id": "PMC1", "span_text": "GP2"},
        {"paper_id": "PMC2", "span_text": "GP2"}, {"paper_id": "PMC1", "span_text": "LRRK2"},
        {"paper_id": "PMC1", "span_text": "Parkinson", "entity_type": "disease"},
    ])
    sheet = sampler.build_sheet(ann, RESOURCES, build_index(HGNC))
    assert len(sheet) == 3 and sheet["n_occurrences"].sum() == 4
    assert sheet["mention_id"].is_unique and (sheet["label"] == "").all()
    assert sheet.iloc[0]["stratum"] == "resource_collision"
    assert len(sampler.build_sheet(ann, RESOURCES, build_index(HGNC), collapse=False)) == 4


def test_stratified_sample_size():
    ann = _contract([{"paper_id": f"PMC{i}", "span_text": s} for i in range(20) for s in ("GP2", "LRRK2", "AMB")])
    sheet = sampler.build_sheet(ann, RESOURCES, build_index(HGNC), n=12)
    assert len(sheet) == 12 and sheet["stratum"].value_counts().tolist() == [4, 4, 4]


def test_score_precision_and_compare():
    sheet = pd.DataFrame([
        {"paper_id": "PMC1", "span_text": "GP2", "stratum": "resource_collision", "source": "scilite",
         "n_occurrences": "3", "label": "wrong_type"},
        {"paper_id": "PMC1", "span_text": "LRRK2", "stratum": "hgnc_unambiguous", "source": "scilite",
         "n_occurrences": "1", "label": "correct"},
        {"paper_id": "PMC2", "span_text": "PARK8", "stratum": "hgnc_unambiguous", "source": "scilite",
         "n_occurrences": "1", "label": "Wrong_ID"},
        {"paper_id": "PMC2", "span_text": "AMB", "stratum": "hgnc_ambiguous", "source": "scilite",
         "n_occurrences": "1", "label": ""},
        {"paper_id": "PMC2", "span_text": "X", "stratum": "hgnc_ambiguous", "source": "scilite",
         "n_occurrences": "1", "label": "maybe"},
    ])
    labelled, rejected, n_blank = score.validate_labels(sheet)
    assert len(labelled) == 3 and len(rejected) == 1 and n_blank == 1
    table = score.precision_table(labelled).set_index("stratum")
    assert table.loc["ALL", "precision"] == 1 / 3
    assert table.loc["ALL", "type_precision"] == 2 / 3
    assert table.loc["ALL", "precision_mention"] == 1 / 5
    other = pd.DataFrame([
        {"paper_id": "PMC1", "span_text": "LRRK2", "entity_type": "gene_protein"},
        {"paper_id": "PMC1", "span_text": "GP2", "entity_type": "gene_protein"},
        {"paper_id": "PMC2", "span_text": "PARK8", "entity_type": "variant"},
    ])
    cmp = score.compare(labelled, {"pubtator3": other}).set_index("stratum")
    assert cmp.loc["ALL", "relative_recall"] == 0.5 and cmp.loc["ALL", "fp_rate"] == 1.0


def test_collisions():
    df = find_collisions(RESOURCES, build_index(HGNC))
    assert df["abbreviation"].tolist() == ["GP2"] and df.iloc[0]["match_kind"] == "approved"


def test_manifest(tmp_path):
    path = tmp_path / "misc.tsv"
    pd.DataFrame([
        {"PMID": "1", "DOI": "", "PubMed Central Link": "https://x/PMC11/", "Title": "a",
         "Verification Status": "confirmed", "Abbreviation": "AMP-PD;GP2"},
        {"PMID": "2", "DOI": "", "PubMed Central Link": "", "Title": "b",
         "Verification Status": "confirmed", "Abbreviation": "GP2"},
        {"PMID": "3", "DOI": "", "PubMed Central Link": "https://x/PMC33/", "Title": "c",
         "Verification Status": "confirmed", "Abbreviation": "GP2X"},
    ]).to_csv(path, sep="\t", index=False)
    m = build_manifest(path, "GP2")
    assert m["paper_id"].tolist() == ["PMC11", "2"]
