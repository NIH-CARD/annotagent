"""Filesystem locations: project root, data/cache dirs, and CARD Catalog inputs.

Nothing here hardcodes a machine- or cluster-specific path. External locations
come from CLI flags or environment variables (see `.env.template`).
"""

import logging
import os
import re
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_TIMESTAMP_PATTERNS = (
    (re.compile(r"(\d{8}_\d{6})"), "%Y%m%d_%H%M%S"),
    (re.compile(r"([A-Z][a-z]{2}_\d{1,2}_\d{4})"), "%b_%d_%Y"),
)


def data_dir() -> Path:
    """Return the root directory for caches and outputs.

    Returns:
        `$ANNOTAGENT_DATA_DIR` if set, else `<project root>/data`.
    """
    env = os.environ.get("ANNOTAGENT_DATA_DIR")
    return Path(env).expanduser() if env else PROJECT_ROOT / "data"


def cache_dir() -> Path:
    """Return the on-disk cache directory (downloads, API responses)."""
    return data_dir() / "cache"


def catalog_dir(explicit: Path | str | None = None) -> Path:
    """Resolve the CARD Catalog checkout (read-only input).

    Args:
        explicit: Path given on the command line; takes precedence over the env var.

    Returns:
        Existing directory path.

    Raises:
        FileNotFoundError: If no path is configured or it does not exist.
    """
    raw = explicit or os.environ.get("CARD_CATALOG_DIR")
    if not raw:
        raise FileNotFoundError("CARD Catalog location not set: pass --catalog-dir or set CARD_CATALOG_DIR")
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"CARD Catalog directory not found: {path}")
    return path


def _file_timestamp(path: Path) -> datetime:
    """Parse the timestamp embedded in a catalog file name, falling back to mtime."""
    for pattern, fmt in _TIMESTAMP_PATTERNS:
        match = pattern.search(path.name)
        if match:
            try:
                return datetime.strptime(match.group(1), fmt)
            except ValueError:
                continue
    logger.warning("No timestamp in file name %s; using mtime", path.name)
    return datetime.fromtimestamp(path.stat().st_mtime)


def latest_file(directory: Path, pattern: str) -> Path:
    """Return the most recent file matching a glob, by the timestamp in its name.

    Args:
        directory: Directory to search.
        pattern: Glob pattern, e.g. `scilite_annotations_*.tsv`.

    Returns:
        Path of the newest matching file.

    Raises:
        FileNotFoundError: If nothing matches.
    """
    candidates = sorted(directory.glob(pattern), key=_file_timestamp)
    if not candidates:
        raise FileNotFoundError(f"No file matching {pattern} in {directory}")
    logger.info("Using %s (newest of %d matching %s)", candidates[-1], len(candidates), pattern)
    return candidates[-1]


def catalog_scilite(catalog: Path) -> Path:
    """Return the newest SciLite annotation table in the catalog."""
    return latest_file(catalog / "tables" / "final", "scilite_annotations_*.tsv")


def catalog_misc_publications(catalog: Path) -> Path:
    """Return the newest misc_publications table in the catalog."""
    return latest_file(catalog / "tables" / "final", "misc_publications_*.tsv")


def catalog_inventory(catalog: Path) -> Path:
    """Return the newest resource inventory table in the catalog."""
    return latest_file(catalog / "tables", "resources-inventory-*.tab")
