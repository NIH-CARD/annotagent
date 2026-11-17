"""Build a labelling sheet from contract annotations, stratified by ambiguity.

Strata (first matching rule wins):
  resource_collision  span equals a known resource acronym
  hgnc_ambiguous      span is an HGNC symbol/alias/previous symbol of >1 gene
  hgnc_unambiguous    span maps to exactly one HGNC gene (control)
  no_hgnc_match       span matches no HGNC string (e.g. full protein names)

By default mentions are collapsed per (paper, span, candidate id), on the
"one sense per discourse" assumption: a surface form keeps one meaning within
a paper. `n_occurrences` records how many raw annotations each sheet row
stands for, so scores can be reported per item or per mention.
"""

import hashlib
import logging

import pandas as pd

from annotagent.eval import STRATA
from annotagent.resources.hgnc import HGNCMatch

logger = logging.getLogger(__name__)

SHEET_COLUMNS = [
    "mention_id", "stratum", "paper_id", "section", "span_text", "context",
    "candidate_id", "candidate_ontology", "candidate_label", "entity_type",
    "source", "n_occurrences", "hgnc_candidates", "label", "notes",
]
_KEY = ["source", "paper_id", "span_text", "normalized_id", "entity_type"]


def assign_stratum(span: str, resource_acronyms: dict[str, str], hgnc_index: dict[str, list[HGNCMatch]]) -> str:
    """Return the ambiguity stratum of a surface string."""
    span = span.strip()
    if span in resource_acronyms:
        return "resource_collision"
    genes = {m.hgnc_id for m in hgnc_index.get(span.upper(), [])}
    if len(genes) > 1:
        return "hgnc_ambiguous"
    if len(genes) == 1:
        return "hgnc_unambiguous"
    return "no_hgnc_match"


def _mention_id(values: tuple) -> str:
    return hashlib.sha1("\x1f".join(values).encode()).hexdigest()[:12]


def build_sheet(
    annotations: pd.DataFrame,
    resource_acronyms: dict[str, str],
    hgnc_index: dict[str, list[HGNCMatch]],
    entity_types: tuple[str, ...] = ("gene_protein",),
    n: int | None = None,
    seed: int = 13,
    collapse: bool = True,
) -> pd.DataFrame:
    """Create the labelling sheet.

    Args:
        annotations: Contract rows (any source).
        resource_acronyms: {abbreviation: resource name}.
        hgnc_index: From `annotagent.resources.hgnc.build_index`.
        entity_types: Entity types to include.
        n: Target number of sheet rows, spread evenly across strata; None keeps all.
        seed: Random seed for sampling.
        collapse: Collapse repeated mentions within a paper into one row.

    Returns:
        Sheet with `SHEET_COLUMNS`; `label` and `notes` are blank.
    """
    ann = annotations[annotations["entity_type"].isin(entity_types)].copy()
    logger.info("Sheet input: %d annotations of types %s", len(ann), list(entity_types))
    if collapse:
        grouped = ann.groupby(_KEY, sort=False)
        ann = grouped.first().reset_index()
        ann["n_occurrences"] = grouped.size().values
    else:
        ann = ann.reset_index(drop=True)
        ann["n_occurrences"] = 1
    ann["stratum"] = ann["span_text"].map(lambda s: assign_stratum(s, resource_acronyms, hgnc_index))
    ann["hgnc_candidates"] = ann["span_text"].map(
        lambda s: "|".join(sorted({f"{m.symbol}({m.match_kind})" for m in hgnc_index.get(s.strip().upper(), [])}))
    )
    if n is not None and n < len(ann):
        ann = _stratified_sample(ann, n, seed)
    key_cols = _KEY if collapse else _KEY + ["section", "evidence_sentence"]
    ann["mention_id"] = [_mention_id(tuple(r)) for r in ann[key_cols].astype(str).itertuples(index=False)]
    if not collapse:
        ann["mention_id"] = ann["mention_id"] + "-" + ann.groupby("mention_id").cumcount().astype(str)
    sheet = pd.DataFrame({
        "mention_id": ann["mention_id"],
        "stratum": ann["stratum"],
        "paper_id": ann["paper_id"],
        "section": ann["section"],
        "span_text": ann["span_text"],
        "context": ann["evidence_sentence"],
        "candidate_id": ann["normalized_id"],
        "candidate_ontology": ann["ontology"],
        "candidate_label": ann.get("normalized_label", ""),
        "entity_type": ann["entity_type"],
        "source": ann["source"],
        "n_occurrences": ann["n_occurrences"].astype(int),
        "hgnc_candidates": ann["hgnc_candidates"],
        "label": "",
        "notes": "",
    })
    order = {s: i for i, s in enumerate(STRATA)}
    sheet = sheet.sort_values(["stratum", "span_text", "paper_id"], key=lambda c: c.map(order) if c.name == "stratum" else c)
    counts = sheet.groupby("stratum")["n_occurrences"].agg(["size", "sum"])
    for stratum, row in counts.iterrows():
        logger.info("Stratum %-18s %5d sheet rows covering %6d mentions", stratum, row["size"], row["sum"])
    return sheet.reset_index(drop=True)[SHEET_COLUMNS]


def _stratified_sample(ann: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample ~n rows, equal quota per stratum, redistributing unused quota."""
    sizes = ann["stratum"].value_counts().to_dict()
    quota = {s: 0 for s in sizes}
    remaining = n
    while remaining > 0:
        open_strata = [s for s in sizes if quota[s] < sizes[s]]
        if not open_strata:
            break
        share = max(1, remaining // len(open_strata))
        for s in open_strata:
            add = min(share, sizes[s] - quota[s], remaining)
            quota[s] += add
            remaining -= add
    parts = [ann[ann["stratum"] == s].sample(n=q, random_state=seed) for s, q in quota.items() if q]
    logger.info("Stratified sample quotas: %s", quota)
    return pd.concat(parts)
