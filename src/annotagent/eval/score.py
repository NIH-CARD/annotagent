"""Score annotation sources against a labelled sheet.

Label semantics (for a sheet row proposing span S as type T with id I):
  correct      S is a T and I is right
  wrong_type   S is an entity, but not a T (e.g. GP2 the program)
  wrong_id     S is a T, but I is the wrong identifier
  not_entity   S is not a named entity at all

Metrics per (source, stratum), at item level and mention level
(mention level weights each row by `n_occurrences`):
  precision       correct / labelled
  type_precision  (correct + wrong_id) / labelled

`compare` scores *other* sources on the same gold items, matched on
(paper_id, span_text). The gold set only contains spans the sheet's source
proposed, so recall here is relative recall over those spans, not true recall.
"""

import logging

import pandas as pd

from annotagent.eval import ALLOWED_LABELS
from annotagent.io import VALIDATION_ERRORS_COL

logger = logging.getLogger(__name__)

_TYPE_OK = ("correct", "wrong_id")
_NEGATIVE = ("wrong_type", "not_entity")


def validate_labels(sheet: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split a sheet into labelled rows, invalid rows, and an unlabelled count.

    Args:
        sheet: Labelling sheet (all-string TSV).

    Returns:
        (labelled, rejected, n_unlabelled). `rejected` carries `_validation_errors`.
    """
    labels = sheet["label"].str.strip().str.lower()
    blank = labels == ""
    invalid = ~blank & ~labels.isin(ALLOWED_LABELS)
    rejected = sheet[invalid].copy()
    rejected[VALIDATION_ERRORS_COL] = "label not in " + "|".join(ALLOWED_LABELS) + ": " + sheet.loc[invalid, "label"]
    labelled = sheet[~blank & ~invalid].copy()
    labelled["label"] = labels[~blank & ~invalid]
    labelled["n_occurrences"] = pd.to_numeric(labelled["n_occurrences"], errors="coerce").fillna(1).astype(int)
    logger.info("Sheet: %d rows, %d labelled, %d unlabelled, %d invalid labels",
                len(sheet), len(labelled), int(blank.sum()), int(invalid.sum()))
    return labelled, rejected, int(blank.sum())


def _summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in list(df.groupby(group_cols)) + [(("ALL",) * len(group_cols), df)]:
        keys = keys if isinstance(keys, tuple) else (keys,)
        w = g["n_occurrences"]
        row = dict(zip(group_cols, keys))
        row["items"] = len(g)
        row["mentions"] = int(w.sum())
        for label in ALLOWED_LABELS:
            row[label] = int((g["label"] == label).sum())
        row["precision"] = row["correct"] / len(g) if len(g) else float("nan")
        row["type_precision"] = g["label"].isin(_TYPE_OK).mean() if len(g) else float("nan")
        row["precision_mention"] = w[g["label"] == "correct"].sum() / w.sum() if w.sum() else float("nan")
        row["type_precision_mention"] = w[g["label"].isin(_TYPE_OK)].sum() / w.sum() if w.sum() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def precision_table(labelled: pd.DataFrame) -> pd.DataFrame:
    """Precision of the sheet's own source(s), per stratum and overall.

    Args:
        labelled: Output of `validate_labels`.

    Returns:
        One row per (source, stratum) plus an `ALL` row.
    """
    out = []
    for source, g in labelled.groupby("source"):
        table = _summarize(g, ["stratum"])
        table.insert(0, "source", source)
        out.append(table)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def compare(labelled: pd.DataFrame, others: dict[str, pd.DataFrame], entity_type: str = "gene_protein") -> pd.DataFrame:
    """Score other sources on the gold items.

    For each source and stratum:
      gold_positive    items whose span really is an `entity_type` (correct|wrong_id)
      found            of those, items the source also tags as `entity_type`
      relative_recall  found / gold_positive
      gold_negative    items labelled wrong_type|not_entity
      false_positive   of those, items the source still tags as `entity_type`
      fp_rate          false_positive / gold_negative

    Args:
        labelled: Output of `validate_labels`.
        others: {source name: contract DataFrame}.
        entity_type: Type being evaluated.

    Returns:
        One row per (source, stratum) plus `ALL`.
    """
    gold = labelled.drop_duplicates(["paper_id", "span_text"]).copy()
    gold["positive"] = gold["label"].isin(_TYPE_OK)
    rows = []
    for name, df in others.items():
        tagged = df[df["entity_type"] == entity_type]
        keys = set(zip(tagged["paper_id"], tagged["span_text"].str.strip()))
        papers = set(df["paper_id"])
        g = gold[gold["paper_id"].isin(papers)].copy()
        if len(g) < len(gold):
            logger.warning("%s covers %d of %d gold papers; scoring only covered papers",
                           name, g["paper_id"].nunique(), gold["paper_id"].nunique())
        g["found"] = [(p, s.strip()) in keys for p, s in zip(g["paper_id"], g["span_text"])]
        for stratum, sg in list(g.groupby("stratum")) + [("ALL", g)]:
            pos, neg = sg[sg["positive"]], sg[~sg["positive"]]
            rows.append({
                "source": name,
                "stratum": stratum,
                "gold_items": len(sg),
                "gold_positive": len(pos),
                "found": int(pos["found"].sum()),
                "relative_recall": pos["found"].mean() if len(pos) else float("nan"),
                "gold_negative": len(neg),
                "false_positive": int(neg["found"].sum()),
                "fp_rate": neg["found"].mean() if len(neg) else float("nan"),
            })
    return pd.DataFrame(rows)
