"""Download, cache and index the HGNC complete set (approved symbols, aliases, previous symbols)."""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from annotagent.io import read_tsv
from annotagent.paths import cache_dir

logger = logging.getLogger(__name__)

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
_COLUMNS = ["hgnc_id", "symbol", "name", "status", "alias_symbol", "prev_symbol", "entrez_id", "uniprot_ids"]


@dataclass(frozen=True)
class HGNCMatch:
    """One HGNC entry matched by a surface string.

    Attributes:
        hgnc_id: HGNC identifier (`HGNC:1234`).
        symbol: Approved symbol.
        name: Approved gene name.
        match_kind: `approved`, `alias` or `previous`.
        matched: The HGNC string that matched (case as in HGNC).
    """

    hgnc_id: str
    symbol: str
    name: str
    match_kind: str
    matched: str


def download(dest: Path | None = None, refresh: bool = False) -> Path:
    """Fetch the HGNC complete set unless already cached.

    Args:
        dest: Target file; default `<cache>/hgnc/hgnc_complete_set.txt`.
        refresh: Re-download even if cached.

    Returns:
        Path of the cached file (a `.meta.json` sidecar records URL and date).
    """
    dest = dest or cache_dir() / "hgnc" / "hgnc_complete_set.txt"
    if dest.exists() and not refresh:
        logger.info("Using cached HGNC set %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading HGNC complete set from %s", HGNC_URL)
    resp = requests.get(HGNC_URL, timeout=120)
    resp.raise_for_status()
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    meta = {"url": HGNC_URL, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    logger.info("Saved HGNC set (%d bytes) to %s", len(resp.content), dest)
    return dest


def load(path: Path) -> pd.DataFrame:
    """Read the HGNC complete set (approved entries only).

    Args:
        path: File from `download`.

    Returns:
        DataFrame with the columns needed for symbol lookup.
    """
    df = read_tsv(path, usecols=lambda c: c in _COLUMNS)
    approved = df[df["status"] == "Approved"]
    if len(approved) != len(df):
        logger.info("Ignoring %d non-approved HGNC entries", len(df) - len(approved))
    return approved


def build_index(hgnc: pd.DataFrame) -> dict[str, list[HGNCMatch]]:
    """Index HGNC symbols, aliases and previous symbols by upper-cased string.

    Args:
        hgnc: Output of `load`.

    Returns:
        {UPPERCASE string: [HGNCMatch, ...]}, one entry per (gene, kind) hit.
    """
    index: dict[str, list[HGNCMatch]] = {}
    for row in hgnc.itertuples(index=False):
        for kind, field in (("approved", row.symbol), ("alias", row.alias_symbol), ("previous", row.prev_symbol)):
            for value in filter(None, (v.strip() for v in field.split("|"))):
                index.setdefault(value.upper(), []).append(HGNCMatch(row.hgnc_id, row.symbol, row.name, kind, value))
    logger.info("Indexed %d HGNC surface strings from %d genes", len(index), len(hgnc))
    return index


def lookup(index: dict[str, list[HGNCMatch]], text: str) -> list[HGNCMatch]:
    """Return HGNC entries whose symbol/alias/previous symbol equals `text` (case-insensitive)."""
    return index.get(text.strip().upper(), [])
