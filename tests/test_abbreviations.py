import pandas as pd
import pytest

from annotagent.rules.abbreviations import (
    adjudicate, definitions, find_abbreviations, initials_consistent, is_gene_like,
)

GP2_TEXT = "Samples were genotyped by the Global Parkinson's Genetics Program (GP2). GP2 data are open."


def test_gp2_definition_detected_despite_digit_suffix():
    (abbr,) = find_abbreviations(GP2_TEXT)
    assert abbr.short == "GP2"
    # Schwartz–Hearst returns the shortest covering long form (documented limitation).
    assert abbr.long.endswith("Genetics Program")
    assert GP2_TEXT[abbr.start:abbr.end] == "GP2"


@pytest.mark.parametrize("text,short,long", [
    ("Mutations in leucine-rich repeat kinase 2 (LRRK2) cause PD.", "LRRK2", "leucine-rich repeat kinase 2"),
    ("We used the Alzheimer's Disease Neuroimaging Initiative (ADNI) cohort.", "ADNI",
     "Alzheimer's Disease Neuroimaging Initiative"),
    ("We measured cerebrospinal fluid (CSF) biomarkers.", "CSF", "cerebrospinal fluid"),
    ("PPMI (Parkinson's Progression Markers Initiative) participants were included.", "PPMI",
     "Parkinson's Progression Markers Initiative"),
])
def test_definitions(text, short, long):
    assert definitions(text) == {short: long}


@pytest.mark.parametrize("text", [
    "Patients were older (p < 0.05).",
    "Results are shown in Table 2 (see Methods).",
    "The cohort (n = 120) was followed for ten years.",
])
def test_no_false_definitions(text):
    assert definitions(text) == {}


@pytest.mark.parametrize("long_form,expected", [
    ("Genetics Program", False),
    ("Global Parkinson's Genetics Program", False),
    ("leucine-rich repeat kinase 2", True),
    ("glucocerebrosidase", True),
    ("amyloid precursor protein", True),
    ("Parkinson's disease database", False),
    ("mild cognitive impairment", False),
    ("Calcium And Integrin Binding Family Member 2", True),
    ("Leucine Rich Repeat", True),
    ("family history", False),
])
def test_is_gene_like(long_form, expected):
    assert is_gene_like(long_form) is expected


@pytest.mark.parametrize("short,long_form,expected", [
    ("GP2", "Genetics Program", True),
    ("AAO", "age at onset", True),
    ("RBD", "REM sleep behavior disorder", True),
    ("CTSB", "cathepsin B", False),
    ("SCARB2", "Significant signals with single variant burden analysis", False),
])
def test_initials_consistent(short, long_form, expected):
    assert initials_consistent(short, long_form) is expected


def _ann(paper, span, etype="gene_protein"):
    return {"paper_id": paper, "span_text": span, "entity_type": etype}


def test_adjudicator_suppresses_gp2_and_keeps_genes():
    ann = pd.DataFrame([
        _ann("PMC1", "GP2"),            # defined in doc as the program -> suppressed
        _ann("PMC1", "LRRK2"),          # real gene -> kept
        _ann("PMC2", "GP2"),            # no text, known resource -> suppressed
        _ann("PMC3", "GP2"),            # defined in doc as glycoprotein 2 -> kept despite resource list
        _ann("PMC3", "CTSB"),           # weak definition (cathepsin B) -> kept
        _ann("PMC2", "GP2", "disease"), # other types untouched
    ])
    texts = {
        "PMC1": GP2_TEXT,
        "PMC3": "Pancreatic zymogen granule membrane glycoprotein 2 (GP2) binds bacteria. "
                "Levels of cathepsin B (CTSB) were unchanged.",
    }
    kept, suppressed = adjudicate(ann, {"GP2": "Global Parkinson's Genetics Program"}, texts)
    assert suppressed["paper_id"].tolist() == ["PMC1", "PMC2"]
    assert suppressed.iloc[0]["_adjudication_reason"].startswith("defined_in_document")
    assert suppressed.iloc[1]["_adjudication_reason"].startswith("known_resource_acronym")
    assert len(kept) + len(suppressed) == len(ann)
