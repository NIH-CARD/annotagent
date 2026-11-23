"""Identifier crosswalks used to compare sources that use different ID systems.

Downloads (cached under `<cache>/mappings/`, with a `.meta.json` sidecar):
  MONDO SSSOM   exactMatch external disease IDs (MeSH, UMLS, OMIM, DOID, ...) -> MONDO
  PR promapping UniProtKB / MGI / HGNC / NCBIGene -> PR (exact and is_a)
  MGI report    NCBI Gene ID -> MGI marker (mouse genes)
NCBI Gene -> HGNC comes from the cached HGNC complete set (`annotagent.resources.hgnc`).

All IDs are compared as CURIEs with canonical prefixes (see `curie`).
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

from annotagent.paths import cache_dir

logger = logging.getLogger(__name__)

URLS = {
    "mondo.sssom.tsv": "https://purl.obolibrary.org/obo/mondo/mappings/mondo.sssom.tsv",
    "promapping.txt": "https://proconsortium.org/download/current/promapping.txt",
    "MGI_EntrezGene.rpt": "https://www.informatics.jax.org/downloads/reports/MGI_EntrezGene.rpt",
}

_PREFIXES = {
    "mesh": "MESH", "umls": "UMLS", "omim": "OMIM", "uniprot": "UniProtKB", "uniprotkb": "UniProtKB",
    "ncbitaxon": "NCBITaxon", "ncbigene": "NCBIGene", "go": "GO", "chebi": "CHEBI", "mondo": "MONDO",
    "pr": "PR", "cl": "CL", "uberon": "UBERON", "so": "SO", "mgi": "MGI", "hgnc": "HGNC", "doid": "DOID",
}


def canonical_prefix(prefix: str) -> str:
    """Return the canonical spelling of a CURIE prefix (e.g. `mesh` -> `MESH`)."""
    return _PREFIXES.get(prefix.strip().lower(), prefix.strip())


def curie(ontology: str, ident: str) -> str:
    """Build a canonical CURIE from a contract (ontology, normalized_id) pair.

    Args:
        ontology: Contract `ontology` (e.g. `MESH`, `UniProt`, `GO`).
        ident: Contract `normalized_id`, with or without prefix (`D010300`, `GO:0005634`).

    Returns:
        `PREFIX:local`, or '' if `ident` is empty.
    """
    ident = ident.strip()
    if not ident:
        return ""
    prefix = canonical_prefix(ontology)
    head, sep, local = ident.partition(":")
    if sep and canonical_prefix(head).lower() == prefix.lower():
        return f"{prefix}:{local}"
    return f"{prefix}:{ident}"


def download(name: str, refresh: bool = False) -> Path:
    """Fetch one mapping file unless already cached.

    Args:
        name: Key of `URLS`.
        refresh: Re-download even if cached.

    Returns:
        Path of the cached file.
    """
    dest = cache_dir() / "mappings" / name
    if dest.exists() and not refresh:
        logger.info("Using cached mapping file %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = URLS[name]
    logger.info("Downloading %s", url)
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    meta = {"url": url, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    dest.with_name(dest.name + ".meta.json").write_text(json.dumps(meta, indent=2))
    logger.info("Saved %s (%d bytes)", dest, len(resp.content))
    return dest


def _add(index: dict[str, set[str]], key: str, value: str) -> None:
    index.setdefault(key, set()).add(value)


def load_mondo_sssom(path: Path) -> dict[str, set[str]]:
    """Index MONDO exactMatch mappings by external CURIE.

    Args:
        path: `mondo.sssom.tsv`.

    Returns:
        {external CURIE: {MONDO CURIE, ...}}.
    """
    index: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as fh:
        header = None
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if header is None:
                header = {c: i for i, c in enumerate(cols)}
                continue
            if cols[header["predicate_id"]] != "skos:exactMatch":
                continue
            prefix, _, local = cols[header["object_id"]].partition(":")
            _add(index, f"{canonical_prefix(prefix)}:{local}", cols[header["subject_id"]])
    logger.info("MONDO SSSOM: %d external IDs map to MONDO", len(index))
    return index


def load_promapping(path: Path) -> dict[str, set[str]]:
    """Index PR mappings (exact and is_a) by external CURIE.

    Args:
        path: `promapping.txt` (PR id, external id, relation).

    Returns:
        {external CURIE: {PR CURIE, ...}}.
    """
    index: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3 or cols[2] not in ("exact", "is_a"):
                continue
            prefix, _, local = cols[1].partition(":")
            _add(index, f"{canonical_prefix(prefix)}:{local}", cols[0])
    logger.info("PR promapping: %d external IDs map to PR", len(index))
    return index


def load_mgi_entrez(path: Path) -> dict[str, set[str]]:
    """Index MGI markers by NCBI Gene ID (official markers only).

    Args:
        path: `MGI_EntrezGene.rpt` (col 1 MGI id, col 3 status, col 9 NCBI Gene id).

    Returns:
        {`NCBIGene:<id>`: {`MGI:<id>`}}.
    """
    index: dict[str, set[str]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            cols = line.rstrip("\n").split("\t")
            if len(cols) > 8 and cols[2] == "O" and cols[8].strip():
                _add(index, f"NCBIGene:{cols[8].strip()}", cols[0])
    logger.info("MGI: %d NCBI Gene IDs map to MGI markers", len(index))
    return index


@dataclass
class Crosswalk:
    """Maps a source CURIE into a target ontology.

    Attributes:
        to_mondo: External disease CURIE -> MONDO CURIEs.
        to_pr: UniProtKB/MGI/HGNC/NCBIGene CURIE -> PR CURIEs.
        gene_bridge: NCBIGene CURIE -> MGI/HGNC CURIEs (to reach PR via promapping).
    """

    to_mondo: dict[str, set[str]] = field(default_factory=dict)
    to_pr: dict[str, set[str]] = field(default_factory=dict)
    gene_bridge: dict[str, set[str]] = field(default_factory=dict)

    def map(self, source_curie: str, target: str) -> set[str]:
        """Return the target-ontology CURIEs for a source CURIE.

        Args:
            source_curie: Canonical CURIE from a prediction (see `curie`).
            target: Target prefix (`MONDO`, `PR`, `GO`, ...).

        Returns:
            Set of target CURIEs; empty if there is no route.
        """
        prefix = source_curie.partition(":")[0]
        if prefix == target:
            return {source_curie}
        if target == "MONDO":
            return set(self.to_mondo.get(source_curie, ()))
        if target == "PR":
            out = set(self.to_pr.get(source_curie, ()))
            if prefix == "UniProtKB":
                out.add(f"PR:{source_curie.partition(':')[2]}")
            for bridged in self.gene_bridge.get(source_curie, ()):
                out |= self.to_pr.get(bridged, set())
            return out
        return set()


def build_crosswalk(hgnc_df=None, refresh: bool = False) -> Crosswalk:
    """Download (if needed) and load all mapping files.

    Args:
        hgnc_df: Output of `annotagent.resources.hgnc.load`, for NCBI Gene -> HGNC; optional.
        refresh: Re-download mapping files.

    Returns:
        A ready `Crosswalk`.
    """
    bridge = load_mgi_entrez(download("MGI_EntrezGene.rpt", refresh))
    if hgnc_df is not None:
        for entrez, hgnc_id in zip(hgnc_df["entrez_id"], hgnc_df["hgnc_id"]):
            if entrez.strip():
                _add(bridge, f"NCBIGene:{entrez.strip()}", hgnc_id)
    return Crosswalk(
        to_mondo=load_mondo_sssom(download("mondo.sssom.tsv", refresh)),
        to_pr=load_promapping(download("promapping.txt", refresh)),
        gene_bridge=bridge,
    )
