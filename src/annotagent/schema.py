"""Contracts between annotagent and whatever composes it (e.g. the CARD Catalog).

`Chunk` (input): one passage of a document, as produced by any chunker
(data-gatherer, or annotagent's own corpus loaders). annotagent never imports the
producer; the composer adapts its format to this model.

`Annotation` (output): shared by every annotation source (annotagent, SciLite,
PubTator3). One row per (paper, span). Character offsets are relative to the start of
the `section` text they were found in, and are optional because some sources
(SciLite) only report a mention with its surrounding words.
"""

import json
import logging
from enum import Enum
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from annotagent.io import VALIDATION_ERRORS_COL

logger = logging.getLogger(__name__)


class EntityType(str, Enum):
    """Canonical entity types. Source-specific types are mapped onto these."""

    GENE_PROTEIN = "gene_protein"
    VARIANT = "variant"
    RESOURCE = "resource"
    CELL_MODEL = "cell_model"
    METHOD = "method"
    DISEASE = "disease"
    CHEMICAL = "chemical"
    ORGANISM = "organism"
    BIOLOGICAL_PROCESS = "biological_process"
    CELLULAR_COMPONENT = "cellular_component"
    MOLECULAR_FUNCTION = "molecular_function"
    CELL_TYPE = "cell_type"
    ANATOMY = "anatomy"
    SEQUENCE_FEATURE = "sequence_feature"
    ACCESSION = "accession"
    RELATION = "relation"
    OTHER = "other"


class Annotation(BaseModel):
    """One annotated span in one paper.

    Attributes:
        paper_id: PMCID (`PMC123`) or PMID (digits only).
        section: Section name as reported by the source (e.g. `Abstract`, `Methods`).
        span_text: The annotated text exactly as it appears.
        char_start: Start offset within the section text, if known.
        char_end: End offset (exclusive) within the section text, if known.
        entity_type: Canonical entity type.
        normalized_id: Identifier in `ontology`, without prefix (e.g. `Q66810`); empty if none.
        ontology: Namespace of `normalized_id` (e.g. `UniProt`, `NCBIGene`, `MESH`).
        confidence: Source confidence in [0, 1], if the source provides one.
        evidence_sentence: Sentence (or context window) containing the span.
        source: Producer of the annotation (`annotagent`, `scilite`, `pubtator3`).
        source_version: Version, release or snapshot of the source.
        source_entity_type: Extension: the source's own type label before mapping.
        normalized_label: Extension: the source's display name for `normalized_id`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=True)

    paper_id: str = Field(pattern=r"^(PMC\d+|\d+)$")
    section: str = ""
    span_text: str = Field(min_length=1)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    entity_type: EntityType
    normalized_id: str = ""
    ontology: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_sentence: str = ""
    source: str = Field(min_length=1)
    source_version: str = ""
    source_entity_type: str = ""
    normalized_label: str = ""

    @model_validator(mode="after")
    def _check_offsets(self) -> "Annotation":
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must both be set or both be empty")
        if self.char_start is not None and self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if self.normalized_id and not self.ontology:
            raise ValueError("normalized_id requires an ontology")
        return self


class Chunk(BaseModel):
    """One passage of a document handed to annotagent (input contract).

    Attributes:
        doc_id: Document identifier as used by the producer (PMCID, PMID, DOI, URL, ...).
        chunk_id: Identifier of the passage, unique within the document.
        section: Section title the passage comes from (e.g. `Methods`, `Data availability`).
        text: Passage text.
        char_start: Offset of `text` in the producer's full document text, if known; lets the
            composer map span offsets inside the passage back onto the document.
        source: Producer of the chunk (e.g. `data-gatherer`).
        source_version: Version or commit of the producer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    section: str = ""
    text: str = Field(min_length=1)
    char_start: int | None = Field(default=None, ge=0)
    source: str = ""
    source_version: str = ""


CONTRACT_COLUMNS: list[str] = list(Annotation.model_fields)
_OPTIONAL_NUMERIC = ("char_start", "char_end", "confidence")


def json_schema() -> dict:
    """Return the JSON schema of the output contract (`Annotation`)."""
    return Annotation.model_json_schema()


def json_schema_text() -> str:
    """Return the `Annotation` JSON schema serialized exactly as committed in `schemas/`."""
    return json.dumps(json_schema(), indent=2, sort_keys=True) + "\n"


def chunk_json_schema_text() -> str:
    """Return the `Chunk` JSON schema serialized exactly as committed in `schemas/`."""
    return json.dumps(Chunk.model_json_schema(), indent=2, sort_keys=True) + "\n"


def _row_to_kwargs(row: dict) -> dict:
    """Turn a TSV row (all strings) into model kwargs: '' -> None for numeric fields."""
    out = {k: row.get(k, "") for k in CONTRACT_COLUMNS if k in row}
    for key in _OPTIONAL_NUMERIC:
        if out.get(key, None) == "":
            out[key] = None
    return out


def validate_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate rows against the contract.

    Args:
        df: Candidate rows; columns are contract field names. Extra columns are
            carried into the rejected table for debugging but not into valid rows.

    Returns:
        (valid, rejected): valid rows with exactly `CONTRACT_COLUMNS` (as strings);
        rejected rows with all input columns plus `_validation_errors`.
    """
    valid_rows: list[dict] = []
    rejected_idx: list = []
    errors: list[str] = []
    for idx, row in zip(df.index, df.to_dict(orient="records")):
        try:
            ann = Annotation(**_row_to_kwargs(row))
        except ValidationError as exc:
            rejected_idx.append(idx)
            errors.append("; ".join(f"{'.'.join(map(str, e['loc'])) or 'row'}: {e['msg']}" for e in exc.errors()))
            continue
        valid_rows.append(ann.model_dump())
    valid = pd.DataFrame(valid_rows, columns=CONTRACT_COLUMNS)
    valid = valid.astype(object).where(valid.notna(), "").astype(str)
    rejected = df.loc[rejected_idx].copy()
    rejected[VALIDATION_ERRORS_COL] = errors
    logger.info("Validated %d rows: %d valid, %d rejected", len(df), len(valid), len(rejected))
    return valid, rejected


def write_chunks(chunks: list[Chunk], path: Path) -> Path:
    """Write chunks as JSON Lines (one `Chunk` per line), creating parent directories.

    Args:
        chunks: Validated chunks.
        path: Destination `.jsonl` file.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    logger.info("Wrote %d chunks to %s", len(chunks), path)
    return path


def read_chunks(path: Path) -> list[Chunk]:
    """Read and validate a JSON Lines file of chunks (e.g. frozen data-gatherer output).

    Args:
        path: `.jsonl` file written by `write_chunks`.

    Returns:
        The chunks, in file order.

    Raises:
        ValidationError: If any line does not satisfy the contract.
    """
    with path.open(encoding="utf-8") as f:
        chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
    logger.info("Read %d chunks from %s", len(chunks), path)
    return chunks
