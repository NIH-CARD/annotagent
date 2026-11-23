"""Load known resource acronyms from the CARD Catalog resource inventory (read-only)."""

import logging
from pathlib import Path

from annotagent.io import read_tsv

logger = logging.getLogger(__name__)


def load_resource_acronyms(path: Path) -> dict[str, str]:
    """Map resource abbreviation -> resource name.

    Rows with a non-empty `Remove` column are excluded (logged). Rows without an
    abbreviation are skipped (logged as a count; they cannot collide with a symbol).

    Args:
        path: The catalog's `resources-inventory-*.tab`.

    Returns:
        {abbreviation: resource name}. On duplicate abbreviations the first row wins.
    """
    inv = read_tsv(path)
    for col in ("Resource Name", "Abbreviation"):
        if col not in inv.columns:
            raise ValueError(f"{path} has no '{col}' column")
    if "Remove" in inv.columns:
        removed = inv[inv["Remove"].str.strip() != ""]
    else:
        logger.warning("%s has no 'Remove' column; keeping all rows", path)
        removed = inv.iloc[0:0]
    if len(removed):
        logger.warning("Excluding %d inventory rows marked Remove: %s", len(removed), removed["Resource Name"].tolist())
    kept = inv.drop(removed.index)
    no_abbrev = (kept["Abbreviation"].str.strip() == "").sum()
    if no_abbrev:
        logger.info("%d inventory resources have no abbreviation", no_abbrev)
    acronyms: dict[str, str] = {}
    for abbrev, name in zip(kept["Abbreviation"].str.strip(), kept["Resource Name"].str.strip()):
        if abbrev and abbrev not in acronyms:
            acronyms[abbrev] = name
    logger.info("Loaded %d resource acronyms from %s", len(acronyms), path)
    return acronyms
