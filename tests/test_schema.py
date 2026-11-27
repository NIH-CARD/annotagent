import pandas as pd
import pytest
from pydantic import ValidationError

from annotagent.paths import PROJECT_ROOT
from annotagent.schema import (CONTRACT_COLUMNS, Annotation, Chunk, chunk_json_schema_text, json_schema_text, read_chunks,
                               validate_frame, write_chunks)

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


def test_chunk_contract():
    c = Chunk(doc_id="10.1038/s41531-025-01197-4", chunk_id="3", section="Data availability",
              text="GP2 data are available on AMP PD.", char_start=1200, source="data-gatherer")
    assert c.char_start == 1200
    for bad in ({"text": ""}, {"chunk_id": ""}, {"char_start": -1}, {"extra": "x"}):
        with pytest.raises(ValidationError):
            Chunk(**{"doc_id": "PMC1", "chunk_id": "0", "text": "x", **bad})


def test_committed_chunk_schema_is_current():
    committed = (PROJECT_ROOT / "schemas" / "chunk.schema.json").read_text()
    assert committed == chunk_json_schema_text(), "run `annotagent schema` to regenerate"


def test_chunks_roundtrip_jsonl(tmp_path):
    chunks = [Chunk(doc_id="PMC1", chunk_id=str(i), section="Methods", text=f"GP2 genotyping {i}",
                    source="data-gatherer") for i in range(3)]
    path = write_chunks(chunks, tmp_path / "frozen" / "PMC1.jsonl")
    assert read_chunks(path) == chunks
    path.write_text(path.read_text() + '{"doc_id": "PMC1", "chunk_id": "9", "text": ""}\n')
    with pytest.raises(ValidationError):
        read_chunks(path)
