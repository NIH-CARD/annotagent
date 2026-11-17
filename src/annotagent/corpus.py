"""Build a paper manifest for one catalog resource from `misc_publications` (read-only).

The GP2 manifest is the Phase 1 sandbox corpus: it is where the SciLite
"GP2 = viral glycoprotein" failure was found.
"""

import logging
import re
from pathlib import Path

import pandas as pd

from annotagent.io import read_tsv

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = ["paper_id", "pmid", "pmcid", "doi", "title", "verification_status", "abbreviations"]
_PMC = re.compile(r"(PMC\d+)")


def build_manifest(misc_publications: Path, abbreviation: str = "GP2") -> pd.DataFrame:
    """List papers tagged with a resource abbreviation.

    Matching is exact against the `;`-separated `Abbreviation` column.
    `paper_id` is the PMCID when available, otherwise the PMID; papers with
    neither are logged and kept with an empty `paper_id`.

    Args:
        misc_publications: The catalog's `misc_publications_*.tsv`.
        abbreviation: Resource abbreviation, e.g. `GP2`.

    Returns:
        One row per paper with `MANIFEST_COLUMNS`.
    """
    pubs = read_tsv(misc_publications)
    tags = pubs["Abbreviation"].str.split(";").map(lambda xs: {x.strip() for x in xs})
    hits = pubs[tags.map(lambda s: abbreviation in s)]
    pmcid = hits["PubMed Central Link"].str.extract(_PMC, expand=False).fillna("")
    manifest = pd.DataFrame({
        "pmid": hits["PMID"].str.strip(),
        "pmcid": pmcid,
        "doi": hits["DOI"],
        "title": hits["Title"],
        "verification_status": hits["Verification Status"],
        "abbreviations": hits["Abbreviation"],
    })
    manifest.insert(0, "paper_id", manifest["pmcid"].where(manifest["pmcid"] != "", manifest["pmid"]))
    before = len(manifest)
    manifest = manifest.drop_duplicates("paper_id", keep="first")
    if before != len(manifest):
        logger.warning("Collapsed %d duplicate paper rows for %s", before - len(manifest), abbreviation)
    no_pmc = (manifest["pmcid"] == "").sum()
    if no_pmc:
        logger.warning("%d %s papers have no PMCID (no SciLite coverage possible)", no_pmc, abbreviation)
    if (manifest["paper_id"] == "").any():
        logger.warning("%d %s papers have neither PMCID nor PMID", (manifest["paper_id"] == "").sum(), abbreviation)
    logger.info("%s manifest: %d papers (%d with PMCID)", abbreviation, len(manifest), len(manifest) - no_pmc)
    return manifest.reset_index(drop=True)[MANIFEST_COLUMNS]
