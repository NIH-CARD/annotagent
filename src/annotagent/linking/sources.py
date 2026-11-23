"""Existing annotation sources (PubTator3, SciLite) as linkers on given spans.

CRAFT: a gold mention's predictions are the IDs of the source's aligned mentions
(`annotagent.eval.align`) that overlap it and are routed to its target ontology
(`annotagent.eval.gold.ROUTES`), mapped with the crosswalk. Mentions at exactly
the gold span rank first. A gold mention the source did not tag gets no prediction.

GP2: a mention's predictions are the source's original IDs for that (paper, span),
mapped into the target. Caveat: GP2 gold comes from reviewing exactly these IDs,
and items whose ID was wrong without a suggested fix are not in the task, so
source scores on GP2 are optimistic.
"""

import bisect
import logging

import pandas as pd

from annotagent.eval.gold import ROUTES, prediction_curies
from annotagent.linking.lexical import PREDICTION_COLUMNS
from annotagent.linking.tasks import TARGETS, GeneMapper, _mention_id, _to_target
from annotagent.resources.mappings import Crosswalk, curie

logger = logging.getLogger(__name__)


def craft_predictions(gold: pd.DataFrame, aligned: pd.DataFrame, xwalk: Crosswalk, method: str) -> pd.DataFrame:
    """Predictions of one aligned source for every CRAFT gold mention.

    Args:
        gold: CRAFT gold contract rows (document offsets).
        aligned: The source's rows after `align.align` (with ref_start/ref_end).
        xwalk: Crosswalk.
        method: Method name to record (e.g. `pubtator3`).

    Returns:
        Predictions table.
    """
    by_paper: dict[str, list] = {}
    for row in aligned.itertuples(index=False):
        if row.entity_type == "relation":
            continue
        by_paper.setdefault(row.paper_id, []).append((int(row.ref_start), int(row.ref_end), row))
    for items in by_paper.values():
        items.sort(key=lambda x: x[0])
    starts = {p: [s for s, _, _ in items] for p, items in by_paper.items()}
    max_len = max((e - s for items in by_paper.values() for s, e, _ in items), default=1)
    rows = []
    for g in gold.itertuples(index=False):
        c = curie(g.ontology, g.normalized_id)
        target = c.partition(":")[0]
        gs, ge = int(g.char_start), int(g.char_end)
        items = by_paper.get(g.paper_id, [])
        lo = bisect.bisect_left(starts.get(g.paper_id, []), gs - max_len)
        hi = bisect.bisect_left(starts.get(g.paper_id, []), ge)
        route = ROUTES.get(target, {target: None})
        ranked: dict[str, tuple[int, str]] = {}
        for s, e, row in items[lo:hi]:
            if e <= gs:
                continue
            for pc in prediction_curies(row):
                prefix = pc.partition(":")[0]
                if prefix not in route or (route[prefix] is not None and row.entity_type not in route[prefix]):
                    continue
                for t in xwalk.map(pc, target):
                    key = (0 if (s, e) == (gs, ge) else 1, t)
                    if t not in ranked or key < ranked[t]:
                        ranked[t] = key
        mid = _mention_id("craft", g.paper_id, g.char_start, g.char_end, c)
        for i, t in enumerate(sorted(ranked, key=lambda x: ranked[x])):
            rows.append({"mention_id": mid, "method": method, "rank": i + 1, "curie": t,
                         "score": 1.0 if ranked[t][0] == 0 else 0.5, "pass": ""})
    out = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    logger.info("%s on CRAFT spans: predictions for %d of %d gold mentions",
                method, out["mention_id"].nunique(), len(gold))
    return out


def gp2_predictions(review: pd.DataFrame, source: str, genes: GeneMapper, xwalk: Crosswalk,
                    redirects: dict[str, dict[str, str]]) -> pd.DataFrame:
    """The original IDs of one source on the GP2 review items.

    Args:
        review: `annotation_review.tsv`.
        source: `pubtator3` or `scilite`.
        genes: Gene ID mapper.
        xwalk: Crosswalk.
        redirects: {prefix: {old: current}}.

    Returns:
        Predictions table.
    """
    preds: dict[str, set[str]] = {}
    for r in review[review["source"] == source].itertuples(index=False):
        target = TARGETS.get(r.entity_type)
        if target is None:
            continue
        mid = _mention_id("gp2", r.paper_id, r.span_text, target)
        for part in r.normalized_id.split(";"):
            c = curie(r.ontology, part)
            if c:
                preds.setdefault(mid, set()).update(_to_target(c, target, genes, xwalk, redirects))
    rows = [{"mention_id": m, "method": source, "rank": i + 1, "curie": c, "score": 1.0, "pass": ""}
            for m, ids in preds.items() for i, c in enumerate(sorted(ids))]
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
