"""Convert the CARD Catalog's Europe PMC SciLite annotation table into the contract.

The catalog table is read-only input. It is quoted TSV: some Prefix/Postfix
fields contain tabs or newlines inside double quotes, so it must be parsed with
quote handling (the pandas default), not line by line.

SciLite gives no character offsets, only Prefix/Exact/Postfix; offsets are left
empty and the three are joined into `evidence_sentence` as a context window.
"""

import logging
import re
from pathlib import Path

import pandas as pd

from annotagent.io import VALIDATION_ERRORS_COL, read_tsv
from annotagent.schema import EntityType, validate_frame

logger = logging.getLogger(__name__)

SOURCE = "scilite"

EXPECTED_COLUMNS = [
    "PMC ID", "Type", "Exact", "Prefix", "Postfix", "Section", "Provider",
    "Annotation ID", "Tag Name", "Tag URI", "subType", "frequency", "fileName",
]

TYPE_MAP: dict[str, EntityType] = {
    "Gene_Proteins": EntityType.GENE_PROTEIN,
    "Gene": EntityType.GENE_PROTEIN,
    "Gene Mutations": EntityType.VARIANT,
    "Diseases": EntityType.DISEASE,
    "Chemicals": EntityType.CHEMICAL,
    "Clinical Drug": EntityType.CHEMICAL,
    "Organisms": EntityType.ORGANISM,
    "biological_process": EntityType.BIOLOGICAL_PROCESS,
    "cellular_component": EntityType.CELLULAR_COMPONENT,
    "molecular_function": EntityType.MOLECULAR_FUNCTION,
    "Experimental Methods": EntityType.METHOD,
    "Accession Numbers": EntityType.ACCESSION,
    "Resources": EntityType.RESOURCE,
    "Cell Line": EntityType.CELL_MODEL,
    "Gene Disease Relationship": EntityType.RELATION,
    "Gene Drug Relationship": EntityType.RELATION,
    "Disease Drug Relationship": EntityType.RELATION,
}

# (regex on Tag URI, ontology name, function building the id from the match)
_URI_RULES: list[tuple[re.Pattern, str, callable]] = [
    (re.compile(r"uniprot\.org/uniprotkb/([^/]+)"), "UniProt", lambda m: m.group(1)),
    (re.compile(r"purl\.uniprot\.org/uniprot/([^/]+)"), "UniProt", lambda m: m.group(1)),
    (re.compile(r"linkedlifedata\.com/resource/umls(?:-concept|/id)/(C\d+)"), "UMLS", lambda m: m.group(1)),
    (re.compile(r"identifiers\.org/(GO):(\d+)"), "GO", lambda m: f"GO:{m.group(2)}"),
    (re.compile(r"identifiers\.org/taxonomy/(\d+)"), "NCBITaxon", lambda m: m.group(1)),
    (re.compile(r"identifiers\.org/ncbigene/(\d+)"), "NCBIGene", lambda m: m.group(1)),
    (re.compile(r"ebi\.ac\.uk/efo/(EFO_\d+)"), "EFO", lambda m: m.group(1).replace("_", ":")),
    (re.compile(r"purl\.obolibrary\.org/obo/([A-Za-z]+)_(\w+)"), "", lambda m: f"{m.group(1)}:{m.group(2)}"),
    (re.compile(r"[?&]short_form=([A-Za-z]+)_(\w+)"), "", lambda m: f"{m.group(1)}:{m.group(2)}"),
    (re.compile(r"hpoweb/showterm\?id=(HP:\d+)"), "HP", lambda m: m.group(1)),
    (re.compile(r"ihtsdotools\.org/.*conceptId1=(\d+)"), "SCTID", lambda m: m.group(1)),
    (re.compile(r"ensembl\.org/.*?(ENS[A-Z]*[GTP]\d+)"), "Ensembl", lambda m: m.group(1)),
    (re.compile(r"omim\.org/entry/(\d+)"), "OMIM", lambda m: m.group(1)),
    (re.compile(r"identifiers\.org/dbsnp[:/](rs\d+)", re.I), "dbSNP", lambda m: m.group(1)),
    (re.compile(r"identifiers\.org/doi[:/](.+)$", re.I), "DOI", lambda m: m.group(1)),
    (re.compile(r"identifiers\.org/([A-Za-z][\w.]*)[:/](.+)$"), "", lambda m: f"{m.group(1)}:{m.group(2)}"),
    (re.compile(r"scicrunch\.org/resolver/(RRID:[^/?#]+)"), "RRID", lambda m: m.group(1)),
]
_SECTION_URI = re.compile(r"\s*\(https?://[^)]*\)\s*$")


def parse_tag_uri(uri: str) -> tuple[str, str]:
    """Split a SciLite Tag URI into (ontology, identifier).

    Args:
        uri: Tag URI, e.g. `https://www.uniprot.org/uniprotkb/Q66810/entry`.

    Returns:
        (ontology, id). Unknown URI shapes return (host, full URI); empty input returns ("", "").
    """
    uri = uri.strip()
    if not uri:
        return "", ""
    for pattern, ontology, build in _URI_RULES:
        match = pattern.search(uri)
        if match:
            ident = build(match)
            return (ontology or ident.split(":", 1)[0]), ident
    host = re.sub(r"^https?://([^/]+).*$", r"\1", uri)
    return host, uri


def clean_section(section: str) -> str:
    """Strip the trailing ontology URI: `Abstract (http://...)` -> `Abstract`."""
    return _SECTION_URI.sub("", section).strip()


def load(path: Path, paper_ids: set[str] | None = None) -> pd.DataFrame:
    """Read the SciLite table, optionally restricted to some papers.

    Args:
        path: The catalog's `scilite_annotations_*.tsv`.
        paper_ids: PMCIDs to keep; None keeps all.

    Returns:
        Raw SciLite rows (all string columns).

    Raises:
        ValueError: If expected columns are missing.
    """
    raw = read_tsv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path} is missing SciLite columns: {missing}")
    if paper_ids is not None:
        raw = raw[raw["PMC ID"].isin(paper_ids)]
        logger.info("Kept %d SciLite rows for %d requested papers (%d papers present)",
                    len(raw), len(paper_ids), raw["PMC ID"].nunique())
    return raw


def to_contract(raw: pd.DataFrame, source_version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert raw SciLite rows to contract rows.

    Unmapped SciLite types become `other` (raw type kept in `source_entity_type`);
    rows that fail contract validation go to the rejected table with their raw columns.

    Args:
        raw: Rows from `load`.
        source_version: Snapshot label, typically the TSV file stem.

    Returns:
        (valid, rejected) DataFrames.
    """
    unmapped = sorted(set(raw["Type"]) - set(TYPE_MAP))
    if unmapped:
        logger.warning("SciLite types mapped to 'other': %s", unmapped)
    parsed = raw["Tag URI"].map(parse_tag_uri)
    candidates = pd.DataFrame({
        "paper_id": raw["PMC ID"].str.strip(),
        "section": raw["Section"].map(clean_section),
        "span_text": raw["Exact"],
        "char_start": "",
        "char_end": "",
        "entity_type": raw["Type"].map(lambda t: TYPE_MAP.get(t, EntityType.OTHER).value),
        "normalized_id": parsed.str[1],
        "ontology": parsed.str[0],
        "confidence": "",
        "evidence_sentence": [
            " ".join(p.strip() for p in parts if p.strip())
            for parts in zip(raw["Prefix"], raw["Exact"], raw["Postfix"])
        ],
        "source": SOURCE,
        "source_version": source_version,
        "source_entity_type": raw["Type"],
        "normalized_label": raw["Tag Name"],
    }, index=raw.index)
    valid, rejected = validate_frame(candidates)
    rejected = raw.loc[rejected.index].assign(**{VALIDATION_ERRORS_COL: rejected[VALIDATION_ERRORS_COL]})
    unknown_uri = valid["ontology"].str.contains(r"\.", regex=True).sum()
    if unknown_uri:
        logger.warning("%d SciLite rows have an unrecognized Tag URI; ontology set to host", unknown_uri)
    return valid, rejected
