import pandas as pd
import pytest
from pydantic import ValidationError

from annotagent.paths import PROJECT_ROOT
from annotagent.schema import CONTRACT_COLUMNS, Annotation, json_schema_text, validate_frame

BASE = dict(paper_id="PMC123", span_text="GP2", entity_type="gene_protein", source="scilite")


def test_minimal_annotation_is_valid():
    ann = Annotation(**BASE)
    assert ann.char_start is None and ann.entity_type == "gene_protein"


@pytest.mark.parametrize("override", [
    {"paper_id": "PMCxyz"},
    {"span_text": ""},
    {"entity_type": "gene"},
    {"char_start": 5},
    {"char_start": 5, "char_end": 5},
    {"confidence": 1.5},
    {"normalized_id": "Q66810"},
    {"unknown_field": "x"},
])
def test_invalid_annotations_raise(override):
    with pytest.raises(ValidationError):
        Annotation(**{**BASE, **override})


def test_validate_frame_splits_valid_and_rejected():
    df = pd.DataFrame([
        {**BASE, "char_start": "0", "char_end": "3", "confidence": ""},
        {**BASE, "paper_id": "", "char_start": "", "char_end": "", "confidence": ""},
    ])
    valid, rejected = validate_frame(df)
    assert list(valid.columns) == CONTRACT_COLUMNS
    assert len(valid) == 1 and valid.iloc[0]["char_end"] == "3" and valid.iloc[0]["confidence"] == ""
    assert len(rejected) == 1 and "paper_id" in rejected.iloc[0]["_validation_errors"]


def test_committed_json_schema_is_current():
    committed = (PROJECT_ROOT / "schemas" / "annotation.schema.json").read_text()
    assert committed == json_schema_text(), "run `annotagent schema` to regenerate"
