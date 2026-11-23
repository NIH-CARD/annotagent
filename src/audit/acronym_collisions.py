"""Cross catalog resource acronyms with HGNC symbols/aliases to size the collision problem.

Optionally counts how often each colliding acronym is tagged `Gene_Proteins`
by SciLite across the whole catalog, which is the direct measure of harm.
"""

import logging
from pathlib import Path

import pandas as pd

from annotagent.io import read_tsv
from annotagent.resources.hgnc import HGNCMatch

logger = logging.getLogger(__name__)

COLUMNS = [
    "abbreviation", "resource_name", "hgnc_symbol", "hgnc_id", "gene_name", "match_kind",
    "case_exact", "n_genes_for_string", "scilite_gene_mentions", "scilite_papers",
]


def find_collisions(
    resource_acronyms: dict[str, str],
    hgnc_index: dict[str, list[HGNCMatch]],
    scilite_path: Path | None = None,
) -> pd.DataFrame:
    """List every (resource acronym, HGNC gene) collision.

    Args:
        resource_acronyms: {abbreviation: resource name}.
        hgnc_index: From `annotagent.resources.hgnc.build_index`.
        scilite_path: Optional SciLite table for mention counts.

    Returns:
        One row per (acronym, gene, match kind), sorted by SciLite mentions then acronym.
    """
    rows = []
    for abbrev, name in resource_acronyms.items():
        matches = hgnc_index.get(abbrev.upper(), [])
        n_genes = len({m.hgnc_id for m in matches})
        for m in matches:
            rows.append({
                "abbreviation": abbrev,
                "resource_name": name,
                "hgnc_symbol": m.symbol,
                "hgnc_id": m.hgnc_id,
                "gene_name": m.name,
                "match_kind": m.match_kind,
                "case_exact": m.matched == abbrev,
                "n_genes_for_string": n_genes,
            })
    df = pd.DataFrame(rows, columns=COLUMNS[:-2])
    df["scilite_gene_mentions"] = 0
    df["scilite_papers"] = 0
    if scilite_path is not None and not df.empty:
        sc = read_tsv(scilite_path, usecols=["PMC ID", "Type", "Exact"])
        sc = sc[(sc["Type"] == "Gene_Proteins") & sc["Exact"].isin(set(df["abbreviation"]))]
        stats = sc.groupby("Exact").agg(mentions=("PMC ID", "size"), papers=("PMC ID", "nunique"))
        df["scilite_gene_mentions"] = df["abbreviation"].map(stats["mentions"]).fillna(0).astype(int)
        df["scilite_papers"] = df["abbreviation"].map(stats["papers"]).fillna(0).astype(int)
    df = df.sort_values(["scilite_gene_mentions", "abbreviation"], ascending=[False, True]).reset_index(drop=True)
    n_acr = df["abbreviation"].nunique()
    logger.info("%d of %d resource acronyms collide with HGNC strings (%d approved-symbol collisions)",
                n_acr, len(resource_acronyms), df.loc[df["match_kind"] == "approved", "abbreviation"].nunique())
    if scilite_path is not None:
        per_acr = df.drop_duplicates("abbreviation")
        logger.info("Colliding acronyms tagged Gene_Proteins by SciLite: %d mentions in %d acronym/paper pairs",
                    per_acr["scilite_gene_mentions"].sum(), per_acr["scilite_papers"].sum())
    return df
