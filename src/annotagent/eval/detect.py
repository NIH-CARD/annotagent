"""Score span detectors (GLiNER, SciLite, PubTator3) by entity type, with dev-set configuration choice.

CRAFT (human gold, document offsets): per entity type, mention-level span matching:
  span_p / span_r / span_f1     a prediction of the same type overlaps a gold mention
  exact_p / exact_r / exact_f1  identical offsets
GP2 (recall gold from `annotagent.eval.blind`, silver, distinct strings per paper and type):
  item_p / item_r / item_f1     same normalized string and type (strict)
  overlap_r                     a same-type predicted string contains, or is contained in, the gold string
  item_p is a lower bound: the gold misses whatever no source found.

GLiNER is run once per label wording at a low threshold (`linking/gliner.py`). `select` picks, per
model and entity type, the wording and threshold with the best dev F1 (CRAFT dev split; GP2 dev
papers from `gp2_dev_papers`), and also the best single wording + threshold for all types
(a consistent configuration). Test numbers are reported only for those choices.
"""

import bisect
import hashlib
import logging

import pandas as pd

from annotagent.eval.blind import norm_span

logger = logging.getLogger(__name__)

THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
GO_ASPECTS = ("biological_process", "cellular_component", "molecular_function")
# SciLite source types that the Europe PMC adapter leaves as `other` but that match our types
SCILITE_SOURCE_TYPES = {"Gene Ontology": "go", "Anatomy": "anatomy", "Cell": "cell_type"}
# source entity types (SciLite / PubTator3 adapters) that correspond to our detection types
TOOL_TYPES = {"gene_protein", "disease", "chemical", "organism", "biological_process", "cellular_component",
              "molecular_function", "variant", "resource", "cell_model", "cell_type", "anatomy", "sequence_feature"}


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def gp2_dev_papers(papers: list[str], n: int = 6) -> set[str]:
    """Deterministic dev papers: the `n` papers with the smallest md5 of their id."""
    return set(sorted(papers, key=lambda p: hashlib.md5(p.encode()).hexdigest())[:n])


def _index(df: pd.DataFrame) -> dict[tuple[str, str], tuple[list[int], list[int]]]:
    out = {}
    for (p, t), g in df.groupby(["paper_id", "entity_type"]):
        s, e = g["char_start"].astype(int).to_numpy(), g["char_end"].astype(int).to_numpy()
        order = s.argsort(kind="stable")  # numeric order: offsets may arrive as strings
        out[(p, t)] = (s[order].tolist(), e[order].tolist())
    return out


def _overlaps(idx, key, s: int, e: int, max_len: int) -> bool:
    starts, ends = idx.get(key, ([], []))
    lo = bisect.bisect_left(starts, s - max_len)
    hi = bisect.bisect_left(starts, e)
    return any(ends[i] > s for i in range(lo, hi))


def span_scores(gold: pd.DataFrame, preds: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    """Mention-level span scores per entity type.

    Args:
        gold: Gold mentions (paper_id, char_start, char_end, entity_type).
        preds: Predicted spans, same columns, already limited to the scored papers.
        types: Entity types to score.

    Returns:
        One row per type with n_gold, n_pred and span/exact precision, recall, F1.
    """
    rows = []
    for t in types:
        g, p = gold[gold["entity_type"] == t], preds[preds["entity_type"] == t]
        gi, pi = _index(g), _index(p)
        glen = int((g["char_end"].astype(int) - g["char_start"].astype(int)).max()) if len(g) else 1
        plen = int((p["char_end"].astype(int) - p["char_start"].astype(int)).max()) if len(p) else 1
        g_hit = sum(_overlaps(pi, (r.paper_id, t), int(r.char_start), int(r.char_end), plen) for r in g.itertuples())
        p_hit = sum(_overlaps(gi, (r.paper_id, t), int(r.char_start), int(r.char_end), glen) for r in p.itertuples())
        gk = set(zip(g["paper_id"], g["char_start"].astype(int), g["char_end"].astype(int)))
        pk = set(zip(p["paper_id"], p["char_start"].astype(int), p["char_end"].astype(int)))
        ex = len(gk & pk)
        sp, sr = (p_hit / len(p) if len(p) else 0.0), (g_hit / len(g) if len(g) else 0.0)
        ep, er = (ex / len(pk) if pk else 0.0), (ex / len(gk) if gk else 0.0)
        rows.append({"entity_type": t, "n_gold": len(g), "n_pred": len(p), "span_p": sp, "span_r": sr,
                     "span_f1": _f1(sp, sr), "exact_p": ep, "exact_r": er, "exact_f1": _f1(ep, er),
                     "gold_hit": g_hit, "pred_hit": p_hit, "exact_tp": ex, "n_pred_exact": len(pk), "n_gold_exact": len(gk)})
    return pd.DataFrame(rows)


def with_go(df: pd.DataFrame) -> pd.DataFrame:
    """Add a copy of every GO-aspect row typed `go`, to score GO regardless of aspect."""
    go = df[df["entity_type"].isin(GO_ASPECTS)].assign(entity_type="go")
    return pd.concat([df[df["entity_type"] != "go"], go, df[df["entity_type"] == "go"]], ignore_index=True)


def to_items(preds: pd.DataFrame) -> pd.DataFrame:
    """Distinct (paper_id, span_norm, entity_type) items from span predictions."""
    it = preds.assign(span_norm=preds["span_text"].map(norm_span))[["paper_id", "span_norm", "entity_type"]]
    return it.drop_duplicates().reset_index(drop=True)


def item_scores(gold: pd.DataFrame, pred_items: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    """Item-level (distinct string) scores per entity type against the GP2 recall gold.

    Args:
        gold: Gold items (paper_id, span_norm, entity_type), limited to the scored papers.
        pred_items: Predicted items, same columns and papers.
        types: Entity types to score.

    Returns:
        One row per type with n_gold, n_pred, item_p, item_r, item_f1, overlap_r.
    """
    rows = []
    for t in types:
        g, p = gold[gold["entity_type"] == t], pred_items[pred_items["entity_type"] == t]
        gk, pk = set(zip(g["paper_id"], g["span_norm"])), set(zip(p["paper_id"], p["span_norm"]))
        tp = len(gk & pk)
        by_paper: dict[str, list[str]] = {}
        for pp, s in pk:
            if len(s) >= 3:
                by_paper.setdefault(pp, []).append(s)
        ov = sum((pp, s) in pk or any(x in s or (len(s) >= 3 and s in x) for x in by_paper.get(pp, ()))
                 for pp, s in gk)
        ip, ir = (tp / len(pk) if pk else 0.0), (tp / len(gk) if gk else 0.0)
        rows.append({"entity_type": t, "n_gold": len(gk), "n_pred": len(pk), "item_p": ip, "item_r": ir,
                     "item_f1": _f1(ip, ir), "overlap_r": ov / len(gk) if gk else 0.0, "tp": tp, "overlap_hit": ov})
    return pd.DataFrame(rows)


def micro(scores: pd.DataFrame) -> dict:
    """Pool a per-type table (`span_scores` or `item_scores`) into one ALL row (micro-averaged)."""
    if "gold_hit" in scores:
        sp = scores.pred_hit.sum() / scores.n_pred.sum() if scores.n_pred.sum() else 0.0
        sr = scores.gold_hit.sum() / scores.n_gold.sum() if scores.n_gold.sum() else 0.0
        ep = scores.exact_tp.sum() / scores.n_pred_exact.sum() if scores.n_pred_exact.sum() else 0.0
        er = scores.exact_tp.sum() / scores.n_gold_exact.sum() if scores.n_gold_exact.sum() else 0.0
        return {"entity_type": "ALL", "n_gold": scores.n_gold.sum(), "n_pred": scores.n_pred.sum(), "span_p": sp,
                "span_r": sr, "span_f1": _f1(sp, sr), "exact_p": ep, "exact_r": er, "exact_f1": _f1(ep, er)}
    ip = scores.tp.sum() / scores.n_pred.sum() if scores.n_pred.sum() else 0.0
    ir = scores.tp.sum() / scores.n_gold.sum() if scores.n_gold.sum() else 0.0
    return {"entity_type": "ALL", "n_gold": scores.n_gold.sum(), "n_pred": scores.n_pred.sum(), "item_p": ip,
            "item_r": ir, "item_f1": _f1(ip, ir),
            "overlap_r": scores.overlap_hit.sum() / scores.n_gold.sum() if scores.n_gold.sum() else 0.0}


def sweep(runs: dict[tuple[str, str], pd.DataFrame], score_fn, types: list[str]) -> pd.DataFrame:
    """Score every (model, wording) run at every threshold.

    Args:
        runs: {(model, wording): detections with a score column}.
        score_fn: Callable(preds) -> per-type score table with an `f1` column.
        types: Entity types.

    Returns:
        Long table: model, wording, threshold, entity_type, f1 and the score_fn columns.
    """
    out = []
    for (model, wording), det in runs.items():
        for thr in THRESHOLDS:
            s = score_fn(det[det["score"].astype(float) >= thr])
            out.append(s.assign(model=model, wording=wording, threshold=thr))
    return pd.concat(out, ignore_index=True)


def select(dev: pd.DataFrame) -> pd.DataFrame:
    """Pick, per model, the best (wording, threshold) per entity type and the best single one for all types.

    Args:
        dev: `sweep` output on dev data (needs model, wording, threshold, entity_type, f1).

    Returns:
        Rows (model, config, entity_type, wording, threshold, dev_f1); config is `per_type` or `single`.
    """
    rows = []
    for model, g in dev.groupby("model"):
        for t, gt in g.groupby("entity_type"):
            b = gt.sort_values(["f1", "wording", "threshold"], ascending=[False, True, True]).iloc[0]
            rows.append({"model": model, "config": "per_type", "entity_type": t, "wording": b.wording,
                         "threshold": b.threshold, "dev_f1": b.f1})
        macro = g.groupby(["wording", "threshold"])["f1"].mean().reset_index()
        b = macro.sort_values(["f1", "wording", "threshold"], ascending=[False, True, True]).iloc[0]
        for t in sorted(g["entity_type"].unique()):
            f = g[(g.wording == b.wording) & (g.threshold == b.threshold) & (g.entity_type == t)]["f1"].iloc[0]
            rows.append({"model": model, "config": "single", "entity_type": t, "wording": b.wording,
                         "threshold": b.threshold, "dev_f1": f})
    return pd.DataFrame(rows)


def apply(runs: dict[tuple[str, str], pd.DataFrame], selection: pd.DataFrame, model: str, config: str) -> pd.DataFrame:
    """Detections of one model under a selected configuration (each type from its chosen run and threshold)."""
    parts = []
    for r in selection[(selection["model"] == model) & (selection["config"] == config)].itertuples():
        det = runs[(model, r.wording)]
        parts.append(det[(det["entity_type"] == r.entity_type) & (det["score"].astype(float) >= r.threshold)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["paper_id", "entity_type"])


# ---- scorecard (reports/detection_eval_spec.md) --------------------------------------------------

# Types scored per benchmark (resources are out of scope) and the types the macro average runs over
# (GO counted once, any aspect, so it does not weigh three times).
SCORE_TYPES = {
    "craft": ["gene_protein", "disease", "chemical", "organism", "cell_type", "anatomy", "sequence_feature",
              "biological_process", "cellular_component", "molecular_function"],
    "gp2_full": ["gene_protein", "disease", "chemical", "organism", "variant", "cell_model",
                 "biological_process", "cellular_component", "molecular_function"],
}
MACRO_TYPES = {
    "craft": ["gene_protein", "disease", "chemical", "organism", "cell_type", "anatomy", "sequence_feature", "go"],
    "gp2_full": ["gene_protein", "disease", "chemical", "organism", "variant", "cell_model", "go"],
}


def macro(scores: pd.DataFrame, types: list[str]) -> dict:
    """Macro average of precision, recall and F1 over `types` (a type missing from `scores` counts as 0).

    Args:
        scores: Per-type table from `span_scores` (span_*) or `item_scores` (item_*).
        types: Types to average over.

    Returns:
        A MACRO row with the same column names as the inputs' p/r/f1.
    """
    kind = "span" if "span_f1" in scores else "item"
    s = scores.set_index("entity_type")
    vals = {m: [float(s.at[t, f"{kind}_{m}"]) if t in s.index else 0.0 for t in types] for m in ("p", "r", "f1")}
    return {"entity_type": "MACRO", **{f"{kind}_{m}": sum(v) / len(v) for m, v in vals.items()}}


def span_gain(gold: pd.DataFrame, tools: pd.DataFrame, det: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    """Recall the detector adds over the tools, and how precise its added spans are (mention level).

    Args:
        gold: Gold mentions (paper_id, char_start, char_end, entity_type).
        tools: Tool spans (SciLite and PubTator3 together), same columns.
        det: Detector spans, same columns.
        types: Types to report.

    Returns:
        Per type: tools_r, union_r, gain, n_added (detector spans overlapping no tool span of the type) and
        added_p (share of those overlapping a gold mention of the type).
    """
    rows = []
    for t in types:
        g, tl, d = (x[x["entity_type"] == t] for x in (gold, tools, det))
        span = lambda df: int((df["char_end"].astype(int) - df["char_start"].astype(int)).max()) if len(df) else 1  # noqa: E731
        ti, ui, gi = _index(tl), _index(pd.concat([tl, d])), _index(g)
        lt, lu, lg = span(tl), span(pd.concat([tl, d])), span(g)
        hit = lambda idx, ml: sum(_overlaps(idx, (r.paper_id, t), int(r.char_start), int(r.char_end), ml)  # noqa: E731
                                  for r in g.itertuples())
        added = d[[not _overlaps(ti, (r.paper_id, t), int(r.char_start), int(r.char_end), lt) for r in d.itertuples()]]
        ok = sum(_overlaps(gi, (r.paper_id, t), int(r.char_start), int(r.char_end), lg) for r in added.itertuples())
        tr, ur = (hit(ti, lt) / len(g), hit(ui, lu) / len(g)) if len(g) else (0.0, 0.0)
        rows.append({"entity_type": t, "tools_r": tr, "union_r": ur, "gain": ur - tr, "n_added": len(added),
                     "added_p": ok / len(added) if len(added) else 0.0})
    return pd.DataFrame(rows)


def item_gain(gold: pd.DataFrame, tool_items: pd.DataFrame, det_items: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    """`span_gain` for distinct (paper, string, type) items (GP2).

    Args:
        gold: Gold items (paper_id, span_norm, entity_type).
        tool_items: Items produced by the tools.
        det_items: Items produced by the detector.
        types: Types to report.

    Returns:
        Per type: tools_r, union_r, gain, n_added, added_p.
    """
    key = lambda df, t: set(zip(*[df[df["entity_type"] == t][c] for c in ("paper_id", "span_norm")]))  # noqa: E731
    rows = []
    for t in types:
        g, tl, d = key(gold, t), key(tool_items, t), key(det_items, t)
        added = d - tl
        tr, ur = (len(g & tl) / len(g), len(g & (tl | d)) / len(g)) if g else (0.0, 0.0)
        rows.append({"entity_type": t, "tools_r": tr, "union_r": ur, "gain": ur - tr, "n_added": len(added),
                     "added_p": len(added & g) / len(added) if added else 0.0})
    return pd.DataFrame(rows)
