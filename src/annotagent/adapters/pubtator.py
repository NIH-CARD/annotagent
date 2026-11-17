"""Fetch PubTator3 BioC JSON by PMID and convert it into the contract.

API: https://www.ncbi.nlm.nih.gov/research/pubtator3/api
Requests go in batches of at most 100 PMIDs and at most 3 requests per second,
with exponential backoff on 429/5xx/network errors. Each document is cached on
disk as one JSON file per PMID, so re-runs only fetch what is missing.
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from annotagent.paths import cache_dir
from annotagent.io import VALIDATION_ERRORS_COL
from annotagent.schema import CONTRACT_COLUMNS, EntityType, validate_frame

logger = logging.getLogger(__name__)

SOURCE = "pubtator3"
API_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson"
MAX_BATCH = 100
MAX_RPS = 3.0

TYPE_MAP: dict[str, EntityType] = {
    "Gene": EntityType.GENE_PROTEIN,
    "Disease": EntityType.DISEASE,
    "Chemical": EntityType.CHEMICAL,
    "Species": EntityType.ORGANISM,
    "Mutation": EntityType.VARIANT,
    "DNAMutation": EntityType.VARIANT,
    "ProteinMutation": EntityType.VARIANT,
    "SNP": EntityType.VARIANT,
    "Variant": EntityType.VARIANT,
    "CellLine": EntityType.CELL_MODEL,
}
_DEFAULT_ONTOLOGY = {"Gene": "NCBIGene", "Species": "NCBITaxon", "CellLine": "Cellosaurus"}
_RSID = re.compile(r"RS#:(\d+)")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+")


class PubTatorClient:
    """Rate-limited, retrying, caching client for the PubTator3 export endpoint."""

    def __init__(
        self,
        cache_root: Path | None = None,
        session: requests.Session | None = None,
        max_rps: float = MAX_RPS,
        max_retries: int = 5,
        backoff_seconds: float = 2.0,
        timeout: float = 60.0,
    ):
        """Create a client.

        Args:
            cache_root: Directory for cached documents; default `<cache>/pubtator3`.
            session: Optional `requests.Session` (injectable for tests).
            max_rps: Maximum requests per second (PubTator3 asks for <= 3).
            max_retries: Attempts per batch before giving up on it.
            backoff_seconds: Base delay; attempt k waits base * 2**k (or Retry-After).
            timeout: Per-request timeout in seconds.
        """
        self.cache_root = cache_root or cache_dir() / "pubtator3"
        self.session = session or requests.Session()
        self.min_interval = 1.0 / max_rps
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.timeout = timeout
        self._last_request = 0.0

    def _cache_path(self, pmid: str, full: bool) -> Path:
        return self.cache_root / ("full" if full else "abstract") / f"{pmid}.json"

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _request(self, pmids: list[str], full: bool) -> list[dict]:
        """GET one batch with retries.

        Raises:
            RuntimeError: If all retries fail.
        """
        params = {"pmids": ",".join(pmids)}
        if full:
            params["full"] = "true"
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = self.session.get(API_URL, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                delay = self.backoff_seconds * 2**attempt
                logger.warning("PubTator3 request failed (%s); retry %d in %.1fs", exc, attempt + 1, delay)
                time.sleep(delay)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else self.backoff_seconds * 2**attempt
                logger.warning("PubTator3 HTTP %d; retry %d in %.1fs", resp.status_code, attempt + 1, delay)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return parse_response(resp.text)
        raise RuntimeError(f"PubTator3 batch failed after {self.max_retries} attempts (first PMID {pmids[0]})")

    def fetch(self, pmids: Iterable[str], full: bool = True) -> dict[str, dict]:
        """Return BioC documents keyed by PMID, from cache or the API.

        Args:
            pmids: PMIDs to fetch (duplicates and blanks ignored).
            full: Request full text where PubTator3 has it (PMC open access).

        Returns:
            {pmid: BioC document}. PMIDs PubTator3 does not return are logged and omitted.
        """
        wanted = sorted({p.strip() for p in pmids if p and p.strip()})
        docs: dict[str, dict] = {}
        to_fetch = []
        for pmid in wanted:
            path = self._cache_path(pmid, full)
            if path.exists():
                docs[pmid] = json.loads(path.read_text())["document"]
            else:
                to_fetch.append(pmid)
        logger.info("PubTator3: %d PMIDs requested, %d cached, %d to fetch", len(wanted), len(docs), len(to_fetch))
        for i in range(0, len(to_fetch), MAX_BATCH):
            batch = to_fetch[i:i + MAX_BATCH]
            try:
                fetched = self._request(batch, full)
            except (RuntimeError, requests.HTTPError):
                logger.error("PubTator3 batch starting at %s failed", batch[0], exc_info=True)
                continue
            retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for doc in fetched:
                pmid = doc_pmid(doc)
                path = self._cache_path(pmid, full)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"pmid": pmid, "retrieved_at": retrieved_at, "document": doc}))
                docs[pmid] = doc
            missing = set(batch) - {doc_pmid(d) for d in fetched}
            if missing:
                logger.warning("PubTator3 returned nothing for %d PMIDs: %s", len(missing), sorted(missing))
        return docs


def parse_response(text: str) -> list[dict]:
    """Parse a biocjson export body: `{"PubTator3": [...]}`, a JSON list, or JSON lines."""
    text = text.strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, dict):
        return payload.get("PubTator3", [payload] if "passages" in payload else [])
    return payload


def doc_pmid(doc: dict) -> str:
    """Return a document's PMID as a string."""
    return str(doc.get("pmid") or doc.get("id") or str(doc.get("_id", "")).split("|")[0])


def doc_pmcid(doc: dict) -> str:
    """Return a document's PMCID (`PMC...`) if PubTator3 provides one, else ''."""
    pmcid = str(doc.get("pmcid") or "")
    if not pmcid and "|" in str(doc.get("_id", "")):
        pmcid = str(doc["_id"]).split("|")[1]
    if pmcid and pmcid.lower() != "none":
        return pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"
    return ""


def passage_section(passage: dict) -> str:
    """Return a readable section name for a BioC passage (e.g. `Abstract`, `Methods`)."""
    infons = passage.get("infons", {})
    raw = infons.get("section_type") or infons.get("type") or ""
    return raw.replace("_", " ").strip().capitalize()


def document_text(doc: dict) -> str:
    """Concatenate all passage texts of a document (for abbreviation detection)."""
    return "\n".join(p.get("text", "") for p in doc.get("passages", []))


def split_identifier(pubtator_type: str, identifier: str | None) -> tuple[str, str]:
    """Map a PubTator3 identifier to (ontology, id).

    Args:
        pubtator_type: Annotation type (e.g. `Gene`, `Disease`).
        identifier: Raw identifier (e.g. `6622`, `MESH:D010300`, `RS#:34637584;HGVS:...`).

    Returns:
        (ontology, id); ("", "") when there is no usable identifier.
    """
    ident = (identifier or "").strip()
    if ident in {"", "-", "None", "null"}:
        return "", ""
    rsid = _RSID.search(ident)
    if rsid:
        return "dbSNP", f"rs{rsid.group(1)}"
    if ident.startswith("CVCL_"):
        return "Cellosaurus", ident
    if ":" in ident and not ident.startswith(("p.", "c.", "g.")):
        prefix, rest = ident.split(":", 1)
        return prefix.upper(), rest
    return _DEFAULT_ONTOLOGY.get(pubtator_type, pubtator_type), ident


def sentence_around(text: str, start: int, end: int) -> str:
    """Return the sentence of `text` containing [start, end)."""
    left = 0
    for match in _SENTENCE_BREAK.finditer(text, 0, start):
        left = match.end()
    right_match = _SENTENCE_BREAK.search(text, end)
    right = right_match.start() if right_match else len(text)
    return text[left:right].strip()


def to_contract(docs: Iterable[dict], source_version: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert BioC documents into contract rows, one per annotation location.

    `paper_id` is the PMCID when PubTator3 reports one (so rows join with SciLite),
    otherwise the PMID. Offsets are converted from document- to passage-relative.

    Args:
        docs: BioC documents (as returned by `PubTatorClient.fetch`).
        source_version: Version label; default `pubtator3-api`.

    Returns:
        (valid, rejected) DataFrames.
    """
    rows = []
    for doc in docs:
        paper_id = doc_pmcid(doc) or doc_pmid(doc)
        for passage in doc.get("passages", []):
            text = passage.get("text", "")
            p_offset = int(passage.get("offset", 0))
            section = passage_section(passage)
            for ann in passage.get("annotations", []):
                infons = ann.get("infons", {})
                ptype = infons.get("type", "")
                ontology, ident = split_identifier(ptype, infons.get("identifier"))
                for loc in ann.get("locations", []) or [{}]:
                    start = loc.get("offset")
                    length = loc.get("length")
                    rel_start = rel_end = ""
                    span = ann.get("text", "")
                    evidence = ""
                    if start is not None and length is not None:
                        rel_start, rel_end = int(start) - p_offset, int(start) - p_offset + int(length)
                        span = text[rel_start:rel_end] or span
                        evidence = sentence_around(text, rel_start, rel_end)
                    rows.append({
                        "paper_id": paper_id,
                        "section": section,
                        "span_text": span,
                        "char_start": rel_start,
                        "char_end": rel_end,
                        "entity_type": TYPE_MAP.get(ptype, EntityType.OTHER).value,
                        "normalized_id": ident,
                        "ontology": ontology,
                        "confidence": "",
                        "evidence_sentence": evidence,
                        "source": SOURCE,
                        "source_version": source_version or "pubtator3-api",
                        "source_entity_type": ptype,
                        "normalized_label": infons.get("name", "") or "",
                    })
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        logger.warning("No PubTator3 annotations to convert")
        return pd.DataFrame(columns=CONTRACT_COLUMNS), pd.DataFrame(columns=[VALIDATION_ERRORS_COL])
    candidates = candidates.astype(str)
    return validate_frame(candidates)
