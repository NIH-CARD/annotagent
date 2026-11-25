"""Build linking tasks: mentions with given spans and gold IDs in a target ontology.

Columns of a task table:
  mention_id, corpus, paper_id, span_text, context, entity_type, target,
  gold_ids (`;`-separated CURIEs in `target`), n_occurrences, stratum,
  long_form (the span's Schwartz–Hearst long form if the paper defines it, else '')

CRAFT: one row per gold annotation; `target` is the gold CURIE prefix; obsolete
gold IDs are redirected to current terms. Stratum = CRAFT split.

GP2 (silver): one row per (paper, span, target) from the LLM review of SciLite and
PubTator3 annotations (`data/review/gp2/annotation_review.tsv`). Gold = the item's
ID if the final verdict is `ok`, or the reviewer's suggested ID if the issue is
`wrong_id`; IDs are mapped into the target ontology (`TARGETS`). Items with no
usable gold go to the rejected table with `_validation_errors`. Stratum =
`resource_collision` if the span is a catalog resource acronym that is also an
HGNC symbol, else `other`.
"""

import hashlib
import logging

import pandas as pd

from annotagent.io import VALIDATION_ERRORS_COL
from annotagent.resources.mappings import Crosswalk, curie
from annotagent.rules.abbreviations import definitions

logger = logging.getLogger(__name__)

TASK_COLUMNS = ["mention_id", "corpus", "paper_id", "span_text", "context", "entity_type", "target",
                "gold_ids", "n_occurrences", "stratum", "long_form"]

# GP2 entity type -> target ontology
TARGETS = {
    "gene_protein": "HGNC", "disease": "MONDO", "chemical": "CHEBI", "organism": "NCBITaxon",
    "biological_process": "GO", "cellular_component": "GO", "molecular_function": "GO",
}


def add_long_forms(task: pd.DataFrame, texts: dict[str, str]) -> pd.DataFrame:
    """Fill `long_form` from abbreviation definitions found in each paper's full text.

    Args:
        task: Task table.
        texts: {paper_id: full text}.

    Returns:
        The task with `long_form` set.
    """
    defs = {p: definitions(t) for p, t in texts.items()}
    task = task.copy()
    task["long_form"] = [defs.get(p, {}).get(s.strip(), "") for p, s in zip(task["paper_id"], task["span_text"])]
    logger.info("%d of %d mentions are abbreviations defined in their paper", (task["long_form"] != "").sum(), len(task))
    return task


def _mention_id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:12]


def craft_task(gold: pd.DataFrame, manifest: pd.DataFrame, redirects: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Turn CRAFT gold contract rows into a linking task.

    Args:
        gold: `data/corpus/craft/gold.tsv`.
        manifest: CRAFT manifest (for the split).
        redirects: {prefix: {old curie: current curie}} from the target ontologies.

    Returns:
        Task table.
    """
    split = dict(zip(manifest["paper_id"], manifest["split"]))
    rows = []
    n_redirected = 0
    for r in gold.itertuples(index=False):
        c = curie(r.ontology, r.normalized_id)
        prefix = c.partition(":")[0]
        new = redirects.get(prefix, {}).get(c, c)
        n_redirected += new != c
        rows.append({
            "mention_id": _mention_id("craft", r.paper_id, r.char_start, r.char_end, c),
            "corpus": "craft", "paper_id": r.paper_id, "span_text": r.span_text,
            "context": r.evidence_sentence, "entity_type": r.entity_type, "target": prefix,
            "gold_ids": new, "n_occurrences": 1, "stratum": split.get(r.paper_id, ""),
        })
    task = pd.DataFrame(rows, columns=TASK_COLUMNS).drop_duplicates("mention_id")
    logger.info("CRAFT task: %d mentions (%d gold IDs redirected to current terms); per target %s",
                len(task), n_redirected, task["target"].value_counts().to_dict())
    return task


class GeneMapper:
    """Map gene/protein IDs (UniProt, NCBI Gene, HGNC id or symbol) to HGNC ids."""

    def __init__(self, hgnc_df: pd.DataFrame):
        """Index the HGNC complete set.

        Args:
            hgnc_df: Output of `annotagent.resources.hgnc.load`.
        """
        self.by_uniprot, self.by_entrez, self.by_symbol = {}, {}, {}
        for r in hgnc_df.itertuples(index=False):
            for acc in filter(None, r.uniprot_ids.split("|")):
                self.by_uniprot.setdefault(acc.strip(), set()).add(r.hgnc_id)
            if r.entrez_id.strip():
                self.by_entrez.setdefault(r.entrez_id.strip(), set()).add(r.hgnc_id)
            self.by_symbol.setdefault(r.symbol.upper(), set()).add(r.hgnc_id)
        self.ids = set(hgnc_df["hgnc_id"])

    def map(self, c: str) -> set[str]:
        """Return HGNC ids for a canonical CURIE (empty if unmappable, e.g. a mouse UniProt entry)."""
        prefix, _, local = c.partition(":")
        if prefix == "HGNC":
            if c in self.ids:
                return {c}
            if local.isdigit():
                return set()
            return set(self.by_symbol.get(local.upper(), ()))
        if prefix == "UniProtKB":
            return set(self.by_uniprot.get(local.split("-")[0], ()))
        if prefix == "NCBIGene":
            return set(self.by_entrez.get(local, ()))
        return set()


def _to_target(c: str, target: str, genes: GeneMapper, xwalk: Crosswalk, redirects: dict) -> set[str]:
    if target == "HGNC":
        out = genes.map(c)
    else:
        out = xwalk.map(c, target)
    red = redirects.get(target, {})
    return {red.get(x, x) for x in out}


def gp2_task(review: pd.DataFrame, genes: GeneMapper, xwalk: Crosswalk, redirects: dict[str, dict[str, str]],
             collision_spans: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn the GP2 LLM review into a linking task with silver gold IDs.

    Args:
        review: `annotation_review.tsv`.
        genes: Gene ID mapper.
        xwalk: Crosswalk for diseases (to MONDO).
        redirects: {prefix: {old: current}}.
        collision_spans: Upper-cased spans that are both resource acronyms and HGNC symbols.

    Returns:
        (task, rejected) — rejected rows carry `_validation_errors`.
    """
    usable, reasons = [], []
    for r in review.itertuples(index=False):
        target = TARGETS.get(r.entity_type)
        if target is None:
            reasons.append(f"entity type {r.entity_type!r} has no target ontology")
            usable.append(None)
            continue
        if r.final_verdict == "ok":
            raw = [curie(r.ontology, part) for part in r.normalized_id.split(";")]
        elif r.final_issue == "wrong_id" and r.review_suggested_id.strip():
            head, _, tail = r.review_suggested_id.strip().partition(":")
            raw = [curie(head, tail) if tail else r.review_suggested_id.strip()]
        else:
            reasons.append(f"verdict {r.final_verdict}/{r.final_issue or '-'} gives no gold ID")
            usable.append(None)
            continue
        gold = set().union(*(_to_target(c, target, genes, xwalk, redirects) for c in raw if c))
        if not gold:
            reasons.append(f"gold {raw} has no {target} mapping")
            usable.append(None)
            continue
        usable.append((target, gold))
        reasons.append("")
    keep = [u is not None for u in usable]
    rejected = review[[not k for k in keep]].copy()
    rejected[VALIDATION_ERRORS_COL] = [x for x, k in zip(reasons, keep) if not k]
    rows = {}
    for r, u in zip(review.itertuples(index=False), usable):
        if u is None:
            continue
        target, gold = u
        key = (r.paper_id, r.span_text, target)
        row = rows.setdefault(key, {
            "mention_id": _mention_id("gp2", *key), "corpus": "gp2", "paper_id": r.paper_id,
            "span_text": r.span_text, "context": r.example_context, "entity_type": r.entity_type,
            "target": target, "gold": set(), "n_occurrences": 0,
            "stratum": "resource_collision" if r.span_text.strip().upper() in collision_spans else "other",
        })
        row["gold"] |= gold
        row["n_occurrences"] = max(row["n_occurrences"], int(r.n_occurrences or 1))
    for v in rows.values():
        v["gold_ids"] = ";".join(sorted(v.pop("gold")))
    task = pd.DataFrame(list(rows.values()), columns=TASK_COLUMNS)
    logger.info("GP2 task: %d mentions from %d review items (%d rejected); per target %s",
                len(task), len(review), len(rejected), task["target"].value_counts().to_dict())
    return task, rejected


def gp2_full_task(gp2: pd.DataFrame, gold: pd.DataFrame, contexts: dict[tuple[str, str], str],
                  term_ids: dict[str, set[str]], redirects: dict[str, dict[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Linking task over the recall gold set (`review/gp2/blind/gold_recall.tsv`, see annotagent.eval.blind).

    Gold items already in the GP2 review task keep that row (same mention_id, so source predictions
    still match). Other items need a verifier-confirmed ID in the target ontology. Stratum:
    `tool_found` if SciLite or PubTator3 tagged the string with that type (lenient), else `tool_missed`.

    Args:
        gp2: The GP2 review task (`gp2_task`).
        gold: Recall gold with hit flags (`annotagent.eval.blind.add_hits`).
        contexts: {(paper_id, normalized span): example context} from the blind annotations.
        term_ids: {target prefix: current term CURIEs}.
        redirects: {prefix: {old: current}}.

    Returns:
        (task, rejected) — rejected gold items carry `_validation_errors`.
    """
    from annotagent.eval.blind import norm_span

    old = {(r.paper_id, norm_span(r.span_text), r.target): r._asdict() for r in gp2.itertuples(index=False)}
    rows, rejected, no_target = [], [], 0
    for g in gold.itertuples(index=False):
        target = TARGETS.get(g.entity_type)
        if target is None:
            no_target += 1
            continue
        stratum = "tool_found" if str(g.tools_any_overlap) == "True" else "tool_missed"
        prev = old.get((g.paper_id, g.span_norm, target))
        if prev is not None:
            rows.append({**prev, "corpus": "gp2_full", "stratum": stratum, "n_occurrences": g.n_occurrences})
            continue
        red = redirects.get(target, {})
        ids = {red.get(c, c) for c in g.gold_ids.split(";") if c.startswith(f"{target}:")}
        ids &= term_ids.get(target, set())
        if not ids:
            rejected.append({**g._asdict(), VALIDATION_ERRORS_COL: f"no current {target} term among gold_ids {g.gold_ids!r}"})
            continue
        key = (g.paper_id, g.span_text, target)
        rows.append({"mention_id": _mention_id("gp2_full", *key), "corpus": "gp2_full", "paper_id": g.paper_id,
                     "span_text": g.span_text, "context": contexts.get((g.paper_id, g.span_norm), ""),
                     "entity_type": g.entity_type, "target": target, "gold_ids": ";".join(sorted(ids)),
                     "n_occurrences": g.n_occurrences, "stratum": stratum, "long_form": ""})
    task = pd.DataFrame(rows, columns=TASK_COLUMNS)
    logger.info("GP2 full task: %d mentions (%d reused from the review task), %d rejected, %d of a type with no "
                "target ontology; strata %s", len(task), task["mention_id"].isin(gp2["mention_id"]).sum(),
                len(rejected), no_target, task["stratum"].value_counts().to_dict())
    return task, pd.DataFrame(rejected, columns=[*gold.columns, VALIDATION_ERRORS_COL])
