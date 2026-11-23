"""Fetch SciLite annotations from the Europe PMC Annotations API and convert them.

API: https://europepmc.org/AnnotationsApi (`annotationsByArticleIds`, one PMCID per
request, cached on disk as one JSON file per PMCID). The response carries the same
fields as the CARD Catalog's SciLite table, so it is reshaped into those columns
(one row per tag) and converted by `annotagent.adapters.scilite.to_contract`.
Use this for corpora the catalog does not cover (e.g. CRAFT).
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from annotagent.adapters import scilite
from annotagent.paths import cache_dir

logger = logging.getLogger(__name__)

API_URL = "https://www.ebi.ac.uk/europepmc/annotations_api/annotationsByArticleIds"
SOURCE_VERSION = "europepmc-annotations-api"


class EuropePMCClient:
    """Rate-limited, retrying, caching client for the Annotations API."""

    def __init__(
        self,
        cache_root: Path | None = None,
        session: requests.Session | None = None,
        max_rps: float = 5.0,
        max_retries: int = 5,
        backoff_seconds: float = 2.0,
        timeout: float = 60.0,
    ):
        """Create a client.

        Args:
            cache_root: Directory for cached responses; default `<cache>/europepmc_annotations`.
            session: Optional `requests.Session` (injectable for tests).
            max_rps: Maximum requests per second.
            max_retries: Attempts per article before giving up on it.
            backoff_seconds: Base delay; attempt k waits base * 2**k.
            timeout: Per-request timeout in seconds.
        """
        self.cache_root = cache_root or cache_dir() / "europepmc_annotations"
        self.session = session or requests.Session()
        self.min_interval = 1.0 / max_rps
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.timeout = timeout
        self._last_request = 0.0

    def _get(self, pmcid: str) -> list[dict]:
        """GET annotations for one PMCID with retries.

        Raises:
            RuntimeError: If all retries fail.
        """
        params = {"articleIds": f"PMC:{pmcid}", "format": "JSON"}
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self.session.get(API_URL, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                delay = self.backoff_seconds * 2**attempt
                logger.warning("Europe PMC request failed (%s); retry %d in %.1fs", exc, attempt + 1, delay)
                time.sleep(delay)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                delay = self.backoff_seconds * 2**attempt
                logger.warning("Europe PMC HTTP %d; retry %d in %.1fs", resp.status_code, attempt + 1, delay)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Europe PMC annotations failed after {self.max_retries} attempts for {pmcid}")

    def fetch(self, pmcids: Iterable[str]) -> dict[str, dict]:
        """Return the Annotations API record per PMCID, from cache or the API.

        Args:
            pmcids: PMCIDs (`PMC123`); duplicates and blanks ignored.

        Returns:
            {pmcid: record with an `annotations` list}. Articles without annotations
            are cached and returned with an empty list.
        """
        wanted = sorted({p.strip() for p in pmcids if p and p.strip()})
        out: dict[str, dict] = {}
        n_cached = 0
        for pmcid in wanted:
            path = self.cache_root / f"{pmcid}.json"
            if path.exists():
                out[pmcid] = json.loads(path.read_text())["record"]
                n_cached += 1
                continue
            try:
                records = self._get(pmcid)
            except (RuntimeError, requests.HTTPError):
                logger.error("Europe PMC annotations for %s failed", pmcid, exc_info=True)
                continue
            record = records[0] if records else {"pmcid": pmcid, "annotations": []}
            path.parent.mkdir(parents=True, exist_ok=True)
            retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            path.write_text(json.dumps({"pmcid": pmcid, "retrieved_at": retrieved_at, "record": record}))
            out[pmcid] = record
        empty = [p for p, r in out.items() if not r.get("annotations")]
        logger.info("Europe PMC: %d PMCIDs requested, %d cached, %d returned, %d with no annotations",
                    len(wanted), n_cached, len(out), len(empty))
        if empty:
            logger.warning("No SciLite annotations for: %s", empty)
        return out


def to_scilite_raw(records: dict[str, dict]) -> pd.DataFrame:
    """Reshape API records into the catalog SciLite table layout (one row per tag).

    Args:
        records: Output of `EuropePMCClient.fetch`.

    Returns:
        DataFrame with `scilite.EXPECTED_COLUMNS`, all strings.
    """
    rows = []
    for pmcid, record in records.items():
        for ann in record.get("annotations", []):
            for tag in ann.get("tags") or [{}]:
                rows.append({
                    "PMC ID": pmcid, "Type": ann.get("type", ""), "Exact": ann.get("exact", ""),
                    "Prefix": ann.get("prefix", ""), "Postfix": ann.get("postfix", ""),
                    "Section": ann.get("section", ""), "Provider": ann.get("provider", ""),
                    "Annotation ID": ann.get("id", ""), "Tag Name": tag.get("name", ""),
                    "Tag URI": tag.get("uri", ""), "subType": ann.get("subType", ""),
                    "frequency": "", "fileName": "",
                })
    return pd.DataFrame(rows, columns=scilite.EXPECTED_COLUMNS).fillna("").astype(str)


def to_contract(records: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert API records into contract rows via the SciLite converter.

    Args:
        records: Output of `EuropePMCClient.fetch`.

    Returns:
        (valid, rejected) DataFrames.
    """
    return scilite.to_contract(to_scilite_raw(records), source_version=SOURCE_VERSION)
