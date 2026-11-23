"""Place predicted mentions on a reference text (e.g. CRAFT articles) by context.

Sources differ in text and offsets (SciLite has no offsets; PubTator3 offsets are
relative to its own BioC passages), so a mention is located by searching its
`span_text` in the reference text and choosing the occurrence whose neighbouring
characters best match the mention's `evidence_sentence`. Context is compared with
whitespace removed, since sources tokenize differently ("IOP ." vs "IOP."). Spans
with many occurrences are pre-ranked by exact context match and only the top
`FUZZY_TOP_K` are compared fuzzily.

Mentions that cannot be placed are returned with an `_alignment_reason`, never dropped.
"""

import logging
import re
from difflib import SequenceMatcher

import pandas as pd

logger = logging.getLogger(__name__)

ALIGNMENT_REASON_COL = "_alignment_reason"
CONTEXT_CHARS = 40
MIN_CONTEXT_SCORE = 0.6
FUZZY_TOP_K = 5
_WS = re.compile(r"\s+")


def _nows(text: str) -> str:
    return _WS.sub("", text)


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def mention_context(span: str, evidence: str) -> tuple[str, str]:
    """Split an evidence string around the first occurrence of the span.

    Args:
        span: Mention text.
        evidence: Sentence or context window containing the mention.

    Returns:
        (left, right) context, whitespace removed, at most `CONTEXT_CHARS` each; ('', '') if absent.
    """
    i = evidence.find(span)
    if i < 0:
        i = evidence.lower().find(span.lower())
    if i < 0:
        return "", ""
    return _nows(evidence[:i])[-CONTEXT_CHARS:], _nows(evidence[i + len(span):])[:CONTEXT_CHARS]


def find_occurrences(text: str, span: str) -> list[tuple[int, int]]:
    """Find a span in text: exact, then case-insensitive, then with flexible whitespace."""
    span = span.strip()
    if not span:
        return []
    exact = [(m.start(), m.end()) for m in re.finditer(re.escape(span), text)]
    if exact:
        return exact
    pattern = r"\s+".join(re.escape(tok) for tok in span.split())
    return [(m.start(), m.end()) for m in re.finditer(pattern, text, flags=re.IGNORECASE)]


def _contexts(text: str, start: int, end: int, left: str, right: str) -> tuple[str, str]:
    doc_left = _nows(text[max(0, start - 3 * CONTEXT_CHARS):start])[-len(left):] if left else ""
    doc_right = _nows(text[end:end + 3 * CONTEXT_CHARS])[:len(right)] if right else ""
    return doc_left, doc_right


def _affix_score(text: str, start: int, end: int, left: str, right: str) -> float:
    """Cheap score: share of context matching exactly outward from the mention."""
    doc_left, doc_right = _contexts(text, start, end, left, right)
    parts = []
    if left:
        n = next((i for i, (a, b) in enumerate(zip(reversed(left), reversed(doc_left))) if a != b),
                 min(len(left), len(doc_left)))
        parts.append(n / len(left))
    if right:
        n = next((i for i, (a, b) in enumerate(zip(right, doc_right)) if a != b), min(len(right), len(doc_right)))
        parts.append(n / len(right))
    return sum(parts) / len(parts) if parts else 0.0


def _score(text: str, start: int, end: int, left: str, right: str) -> float:
    """Fuzzy score: mean SequenceMatcher ratio of left and right context."""
    doc_left, doc_right = _contexts(text, start, end, left, right)
    parts = [_similarity(ctx, doc) for ctx, doc in ((left, doc_left), (right, doc_right)) if ctx]
    return sum(parts) / len(parts) if parts else 0.0


def align(mentions: pd.DataFrame, texts: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Locate contract-row mentions in reference texts.

    Rows sharing (paper, span, evidence) are placed together at the same location
    (e.g. one SciLite mention with several tags). An occurrence is accepted if it is
    the only one and the context does not contradict it, or if its context score is
    at least `MIN_CONTEXT_SCORE` (mean of left/right similarity).

    Args:
        mentions: Contract rows (`paper_id`, `span_text`, `evidence_sentence`, ...).
        texts: {paper_id: reference text}.

    Returns:
        (aligned, unaligned): aligned rows gain `ref_start`, `ref_end` (ints) and
        `align_score`; unaligned rows gain `_alignment_reason`.
    """
    keys = ["paper_id", "span_text", "evidence_sentence"]
    placed: dict[tuple, tuple[int, int, float] | str] = {}
    used: dict[str, set[tuple[int, int]]] = {}
    for key in mentions[keys].drop_duplicates().itertuples(index=False, name=None):
        paper, span, evidence = key
        text = texts.get(paper)
        if text is None:
            placed[key] = "paper_not_in_reference"
            continue
        occ = find_occurrences(text, span)
        if not occ:
            placed[key] = "span_not_found"
            continue
        left, right = mention_context(span, evidence)
        taken = used.setdefault(paper, set())
        if len(occ) > FUZZY_TOP_K:
            occ = sorted(occ, key=lambda loc: _affix_score(text, *loc, left, right), reverse=True)[:FUZZY_TOP_K]
        scored = sorted(((_score(text, s, e, left, right), (s, e)) for s, e in occ), reverse=True)
        free = [(sc, loc) for sc, loc in scored if loc not in taken] or scored
        best_score, best = free[0]
        has_context = bool(left or right)
        if best_score >= MIN_CONTEXT_SCORE or (len(occ) == 1 and (not has_context or best_score >= 0.3)):
            placed[key] = (best[0], best[1], round(best_score, 3))
            taken.add(best)
        else:
            placed[key] = "ambiguous_context" if len(occ) > 1 else "context_mismatch"
    results = [placed[k] for k in mentions[keys].itertuples(index=False, name=None)]
    ok = pd.Series([isinstance(r, tuple) for r in results], index=mentions.index)
    aligned = mentions[ok].copy()
    aligned["ref_start"] = [r[0] for r in results if isinstance(r, tuple)]
    aligned["ref_end"] = [r[1] for r in results if isinstance(r, tuple)]
    aligned["align_score"] = [r[2] for r in results if isinstance(r, tuple)]
    unaligned = mentions[~ok].copy()
    unaligned[ALIGNMENT_REASON_COL] = [r for r in results if not isinstance(r, tuple)]
    logger.info("Aligned %d of %d mentions; unaligned by reason: %s", len(aligned), len(mentions),
                unaligned[ALIGNMENT_REASON_COL].value_counts().to_dict())
    return aligned, unaligned
