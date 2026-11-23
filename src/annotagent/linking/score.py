"""Score linking predictions against a task's gold IDs.

Per (corpus, target, stratum, method), over task mentions (each GP2 mention is one
(paper, span, target) item, not weighted by occurrences):
  n          mentions
  coverage   share with at least one prediction
  acc1       top-1 prediction is a gold ID
  r5, r10    a gold ID is among the top 5 / 10 predictions
  acc1_hier  top-1 is a gold ID, or an is_a ancestor/descendant of one within
             `HIER_HOPS` steps (credits granularity choices such as Mus vs Mus musculus)

Strata: `all`; the task's own `stratum` (CRAFT split, GP2 resource collisions); and
`lexical` = whether a gold term has a name equal to the span (case-insensitive),
which separates string lookup from real disambiguation/normalization.
"""

import logging

import pandas as pd

from annotagent.resources.ontology import Ontology

logger = logging.getLogger(__name__)

HIER_HOPS = 3


def _hier_ok(pred: str, gold: set[str], onto: Ontology | None) -> bool:
    if pred in gold:
        return True
    if onto is None:
        return False
    pred_anc = onto.ancestors(pred, HIER_HOPS)
    return any(g in pred_anc or pred in onto.ancestors(g, HIER_HOPS) for g in gold)


def mention_outcomes(task: pd.DataFrame, preds: pd.DataFrame, ontologies: dict[str, Ontology]) -> pd.DataFrame:
    """Per-mention outcome of one method.

    Args:
        task: Task table.
        preds: Predictions of one method (mention_id, rank, curie).
        ontologies: {prefix: Ontology}, for hierarchy-lenient scoring.

    Returns:
        task columns plus has_pred, top1, acc1, r5, r10, acc1_hier.
    """
    ranked = preds.assign(rank=preds["rank"].astype(int)).sort_values(["mention_id", "rank"])
    top = ranked.groupby("mention_id")["curie"].apply(list).to_dict()
    out = task.copy()
    rows = []
    for r in task.itertuples(index=False):
        gold = set(r.gold_ids.split(";"))
        cands = top.get(r.mention_id, [])
        top1 = cands[0] if cands else ""
        rows.append({
            "has_pred": bool(cands), "top1": top1, "acc1": top1 in gold,
            "r5": bool(gold & set(cands[:5])), "r10": bool(gold & set(cands[:10])),
            "acc1_hier": bool(top1) and _hier_ok(top1, gold, ontologies.get(r.target)),
        })
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def lexical_stratum(task: pd.DataFrame, ontologies: dict[str, Ontology]) -> pd.Series:
    """`in_dictionary` if a gold term has a name equal to the span (case-insensitive), else `not_in_dictionary`."""
    needed = {g for gold in task["gold_ids"] for g in gold.split(";")}
    names: dict[str, set[str]] = {}
    for onto in ontologies.values():
        sub = onto.names[onto.names["curie"].isin(needed)]
        for c, n in zip(sub["curie"], sub["name"]):
            names.setdefault(c, set()).add(" ".join(n.lower().split()))
    return pd.Series([
        "in_dictionary" if any(" ".join(s.lower().split()) in names.get(g, ()) for g in gold.split(";"))
        else "not_in_dictionary"
        for s, gold in zip(task["span_text"], task["gold_ids"])
    ], index=task.index)


def summarize(outcomes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate per-mention outcomes of several methods.

    Args:
        outcomes: {method: output of `mention_outcomes`, with a `lexical` column}.

    Returns:
        One row per (corpus, target, stratum_type, stratum, method), with `ALL` targets.
    """
    rows = []
    metrics = ["has_pred", "acc1", "r5", "r10", "acc1_hier"]
    for method, df in outcomes.items():
        df = pd.concat([df, df.assign(target="ALL")])
        for stype, col in (("all", None), ("stratum", "stratum"), ("lexical", "lexical")):
            keys = ["corpus", "target"] + ([col] if col else [])
            for key, g in df.groupby(keys):
                key = key if isinstance(key, tuple) else (key,)
                row = {"corpus": key[0], "target": key[1], "stratum_type": stype,
                       "stratum": key[2] if col else "all", "method": method, "n": len(g)}
                row.update({("coverage" if m == "has_pred" else m): round(g[m].mean(), 4) for m in metrics})
                rows.append(row)
    return pd.DataFrame(rows)
