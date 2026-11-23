"""Score sources against a gold corpus with offsets (e.g. CRAFT), per target ontology.

Gold rows carry document offsets (`char_start`/`char_end`); predictions must first be
placed on the same text with `annotagent.eval.align` (`ref_start`/`ref_end`).
Prediction IDs are mapped into each gold ontology with a `Crosswalk`
(e.g. MeSH -> MONDO, NCBI Gene -> PR). A prediction is *relevant* to a gold
ontology if its ID system has a route there (`ROUTES`); *mapped* if the route
produced at least one target ID.

Mention level (unit = one location; rows at the same location are merged):
  span_p / span_r      a relevant prediction overlaps a gold mention, ID ignored
  lenient_p / _r / _f1 overlap and a mapped ID equals the gold ID
  strict_p / _r / _f1  identical offsets and a mapped ID equals the gold ID
  Precision over relevant (span) or mapped (lenient, strict) predictions.
Concept level (unit = (paper, concept)):
  concept_p / _r / _f1 a paper's predicted concepts (mapped) vs its gold concepts.

Only gold papers the source returned anything for are scored (`papers`).
Relation rows (e.g. SciLite gene-disease sentences) are not mentions and are skipped.
"""

import bisect
import logging

import pandas as pd

from annotagent.resources.mappings import Crosswalk, curie

logger = logging.getLogger(__name__)

# gold ontology -> {prediction ID prefix: allowed prediction entity types (None = any)}
ROUTES: dict[str, dict[str, set[str] | None]] = {
    "MONDO": {"MONDO": None, "MESH": {"disease"}, "UMLS": {"disease"}, "OMIM": {"disease"}, "DOID": {"disease"}},
    "PR": {"PR": None, "UniProtKB": {"gene_protein"}, "NCBIGene": {"gene_protein"}},
    "GO": {"GO": None},
    "CHEBI": {"CHEBI": None},
    "NCBITaxon": {"NCBITaxon": None},
    "CL": {"CL": None},
    "UBERON": {"UBERON": None},
    "SO": {"SO": None},
}


_COUNTS = ("gold_mentions", "relevant", "mapped", "span_tp", "span_gold_hit", "lenient_tp", "lenient_gold_hit",
           "strict_tp", "strict_gold_hit", "gold_concepts", "pred_concepts", "concept_tp", "concept_gold_hit")


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def prediction_curies(row) -> list[str]:
    """Return canonical CURIEs of a prediction row (PubTator3 may list several, `;`-separated)."""
    return [c for c in (curie(row.ontology, part) for part in row.normalized_id.split(";")) if c]


def _units(preds: pd.DataFrame, target: str, xwalk: Crosswalk) -> pd.DataFrame:
    """Collapse predictions relevant to `target` into location units with mapped IDs."""
    route = ROUTES.get(target, {target: None})
    rows = []
    for row in preds.itertuples(index=False):
        if row.entity_type == "relation":
            continue
        for c in prediction_curies(row):
            prefix = c.partition(":")[0]
            if prefix not in route or (route[prefix] is not None and row.entity_type not in route[prefix]):
                continue
            rows.append((row.paper_id, int(row.ref_start), int(row.ref_end), c, frozenset(xwalk.map(c, target))))
    if not rows:
        return pd.DataFrame(columns=["paper_id", "start", "end", "source_ids", "mapped"])
    df = pd.DataFrame(rows, columns=["paper_id", "start", "end", "source_id", "mapped"])
    return (df.groupby(["paper_id", "start", "end"], as_index=False)
              .agg(source_ids=("source_id", frozenset), mapped=("mapped", lambda s: frozenset().union(*s))))


class _GoldIndex:
    """Gold mentions of one ontology, indexed per paper for overlap queries."""

    def __init__(self, gold: pd.DataFrame):
        self.by_paper: dict[str, tuple[list[int], list[tuple[int, int, str, int]]]] = {}
        self.max_len = 1
        for paper, g in gold.groupby("paper_id"):
            items = sorted(zip(g["char_start"].astype(int), g["char_end"].astype(int), g["curie"], g.index))
            self.by_paper[paper] = ([s for s, *_ in items], items)
            self.max_len = max(self.max_len, max(e - s for s, e, *_ in items))

    def overlapping(self, paper: str, start: int, end: int) -> list[tuple[int, int, str, int]]:
        """Gold mentions in `paper` overlapping [start, end)."""
        starts, items = self.by_paper.get(paper, ([], []))
        hi = bisect.bisect_left(starts, end)
        lo = bisect.bisect_left(starts, start - self.max_len)
        return [it for it in items[lo:hi] if it[1] > start]


def score_source(gold: pd.DataFrame, aligned: pd.DataFrame, xwalk: Crosswalk, papers: set[str]) -> pd.DataFrame:
    """Score one source's aligned predictions against gold, per gold ontology.

    Args:
        gold: Gold contract rows with document offsets.
        aligned: Output of `align.align` for one source.
        xwalk: Identifier crosswalk.
        papers: Papers the source covers; gold is restricted to these.

    Returns:
        One row per gold ontology, plus `ALL` (micro-averaged over ontologies).
    """
    gold = gold[gold["paper_id"].isin(papers)].copy()
    gold["curie"] = [curie(o, i) for o, i in zip(gold["ontology"], gold["normalized_id"])]
    gold["target"] = [c.partition(":")[0] for c in gold["curie"]]
    rows, totals = [], dict.fromkeys(_COUNTS, 0)
    for target, g in gold.groupby("target"):
        g = g.reset_index(drop=True)
        index = _GoldIndex(g)
        units = _units(aligned, target, xwalk)
        span_hit_gold, len_hit_gold, strict_hit_gold = set(), set(), set()
        span_tp = len_tp = strict_tp = n_mapped = 0
        for u in units.itertuples(index=False):
            hits = index.overlapping(u.paper_id, u.start, u.end)
            span_tp += bool(hits)
            span_hit_gold.update(h[3] for h in hits)
            if not u.mapped:
                continue
            n_mapped += 1
            id_hits = [h for h in hits if h[2] in u.mapped]
            len_tp += bool(id_hits)
            len_hit_gold.update(h[3] for h in id_hits)
            exact = [h for h in id_hits if (h[0], h[1]) == (u.start, u.end)]
            strict_tp += bool(exact)
            strict_hit_gold.update(h[3] for h in exact)
        gold_concepts = set(zip(g["paper_id"], g["curie"]))
        pred_concepts = {}
        for u in units.itertuples(index=False):
            for sid in u.source_ids:
                key = (u.paper_id, sid)
                pred_concepts[key] = pred_concepts.get(key, frozenset()) | u.mapped
        mapped_concepts = {k: v for k, v in pred_concepts.items() if v}
        concept_tp = sum(1 for (p, _), m in mapped_concepts.items() if any((p, c) in gold_concepts for c in m))
        covered = {(p, c) for (p, _), m in mapped_concepts.items() for c in m} & gold_concepts
        counts = {
            "gold_mentions": len(g), "relevant": len(units), "mapped": n_mapped,
            "span_tp": span_tp, "span_gold_hit": len(span_hit_gold), "lenient_tp": len_tp,
            "lenient_gold_hit": len(len_hit_gold), "strict_tp": strict_tp, "strict_gold_hit": len(strict_hit_gold),
            "gold_concepts": len(gold_concepts), "pred_concepts": len(mapped_concepts),
            "concept_tp": concept_tp, "concept_gold_hit": len(covered),
        }
        for k, v in counts.items():
            totals[k] += v
        rows.append({"ontology": target, **counts})
    rows.append({"ontology": "ALL", **totals})
    out = pd.DataFrame(rows)
    out.insert(1, "papers", gold["paper_id"].nunique())
    out["span_p"] = [_ratio(a, b) for a, b in zip(out["span_tp"], out["relevant"])]
    out["span_r"] = [_ratio(a, b) for a, b in zip(out["span_gold_hit"], out["gold_mentions"])]
    for level in ("lenient", "strict"):
        out[f"{level}_p"] = [_ratio(a, b) for a, b in zip(out[f"{level}_tp"], out["mapped"])]
        out[f"{level}_r"] = [_ratio(a, b) for a, b in zip(out[f"{level}_gold_hit"], out["gold_mentions"])]
        out[f"{level}_f1"] = [_f1(p, r) for p, r in zip(out[f"{level}_p"].fillna(0), out[f"{level}_r"].fillna(0))]
    out["concept_p"] = [_ratio(a, b) for a, b in zip(out["concept_tp"], out["pred_concepts"])]
    out["concept_r"] = [_ratio(a, b) for a, b in zip(out["concept_gold_hit"], out["gold_concepts"])]
    out["concept_f1"] = [_f1(p, r) for p, r in zip(out["concept_p"].fillna(0), out["concept_r"].fillna(0))]
    return out
