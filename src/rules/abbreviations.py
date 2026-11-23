"""Schwartz–Hearst abbreviation detection and a baseline gene/protein adjudicator.

Schwartz & Hearst (2003), "A simple algorithm for identifying abbreviation
definitions in biomedical text", PSB. Patterns handled:
`long form (SF)` and `SF (long form)`.

One extension: if the short form ends in a digit suffix that does not occur in
the long form (`GP2`, `ADNI3`, `BioFINDER-2`), matching is retried without it.
Known limitation (inherited from the algorithm): it returns the *shortest*
long form that covers the short-form characters, so `Global Parkinson's
Genetics Program (GP2)` yields `Genetics Program`. The adjudicator only needs
to know the long form is not a gene name, so this does not change its decision.
"""

import logging
import re
from dataclasses import dataclass

import pandas as pd

from annotagent.schema import EntityType

logger = logging.getLogger(__name__)

ADJUDICATION_REASON_COL = "_adjudication_reason"

_PAREN = re.compile(r"\(([^()]+)\)")
_TRAILING_DIGITS = re.compile(r"[-\s]?\d+$")

_RESOURCE_WORDS = re.compile(
    r"\b(program(me)?s?|consortium|consortia|initiative|stud(y|ies)|cohorts?|database|network|project|biobank|"
    r"registry|atlas|repository|cent(er|re)|trials?|survey|archive|platform|resource|alliance|collaborative|"
    r"foundation|institute|partnership|dataset|data|portal|panel|sequencing project)\b",
    re.IGNORECASE,
)
_GENE_WORDS = re.compile(
    r"\b(proteins?|genes?|kinases?|receptors?|factors?|enzymes?|channels?|transporters?|subunits?|domains?|"
    r"homolog\w*|antigens?|ligands?|peptides?|hormones?|glycoproteins?|synucleins?|isoforms?|"
    r"members?|components?|repeats?|binding)\b",
    re.IGNORECASE,
)
_ENZYME_SUFFIX = re.compile(r"^[a-z]{3,}ases?$", re.IGNORECASE)
_NOT_ENZYMES = {"database", "databases", "disease", "diseases", "release", "releases", "phase", "phases",
                "increase", "increases", "decrease", "decreases", "purchase", "case", "cases", "base", "bases"}


@dataclass(frozen=True)
class Abbreviation:
    """A short form defined in text.

    Attributes:
        short: The short form, e.g. `GP2`.
        long: The long form found by Schwartz–Hearst.
        start: Offset of the short form in the input text.
        end: End offset (exclusive) of the short form.
    """

    short: str
    long: str
    start: int
    end: int


def _valid_short_form(sf: str) -> bool:
    """Schwartz–Hearst short-form constraints."""
    return 2 <= len(sf) <= 10 and any(c.isalpha() for c in sf) and sf[0].isalnum() and len(sf.split()) <= 2


def _best_long_form(sf: str, lf: str) -> str | None:
    """Find the shortest suffix of `lf` whose characters cover `sf` (the S–H core)."""
    s_idx, l_idx = len(sf) - 1, len(lf) - 1
    while s_idx >= 0:
        c = sf[s_idx].lower()
        if not c.isalnum():
            s_idx -= 1
            continue
        while l_idx >= 0 and (
            lf[l_idx].lower() != c or (s_idx == 0 and l_idx > 0 and lf[l_idx - 1].isalnum())
        ):
            l_idx -= 1
        if l_idx < 0:
            return None
        l_idx -= 1
        s_idx -= 1
    start = lf.rfind(" ", 0, l_idx + 1) + 1
    return lf[start:].strip()


def _match(sf: str, candidate_lf: str) -> str | None:
    """Try S–H on the full short form, then without a trailing digit suffix."""
    n_words = min(len(sf) + 5, 2 * len(sf))
    words = candidate_lf.split()
    lf = " ".join(words[-n_words:])
    found = _best_long_form(sf, lf)
    if found is None:
        stripped = _TRAILING_DIGITS.sub("", sf)
        if stripped != sf and len(stripped) >= 2:
            found = _best_long_form(stripped, lf)
    if found is None or len(found) <= len(sf) or sf.lower() in found.lower().split():
        return None
    return found


def find_abbreviations(text: str) -> list[Abbreviation]:
    """Detect abbreviation definitions in text.

    Args:
        text: Any amount of text; definitions are searched sentence-locally.

    Returns:
        Definitions in order of appearance.
    """
    found: list[Abbreviation] = []
    for m in _PAREN.finditer(text):
        inner = re.split(r"[;,]\s", m.group(1))[0].strip()
        dot = text.rfind(". ", 0, m.start())
        sent_start = max(dot + 2 if dot >= 0 else 0, text.rfind("\n", 0, m.start()) + 1)
        before = text[sent_start:m.start()].rstrip()
        if _valid_short_form(inner):
            lf = _match(inner, before)
            if lf:
                sf_start = m.start(1) + m.group(1).find(inner)
                found.append(Abbreviation(inner, lf, sf_start, sf_start + len(inner)))
                continue
        # Reverse pattern: SF (long form)
        prev_word = re.search(r"(\S+)$", before)
        if prev_word and len(inner.split()) > 1:
            sf = prev_word.group(1).strip(".,;:")
            if _valid_short_form(sf):
                lf = _match(sf, inner)
                if lf:
                    sf_start = sent_start + prev_word.start(1)
                    found.append(Abbreviation(sf, lf, sf_start, sf_start + len(sf)))
    return found


def definitions(text: str) -> dict[str, str]:
    """Return {short form: long form} using the first definition of each short form."""
    out: dict[str, str] = {}
    for abbr in find_abbreviations(text):
        out.setdefault(abbr.short, abbr.long)
    return out


def is_gene_like(long_form: str) -> bool:
    """True if the long form reads like a gene/protein name."""
    if _RESOURCE_WORDS.search(long_form):
        return False
    tokens = re.findall(r"[A-Za-z]+", long_form)
    enzyme = any(_ENZYME_SUFFIX.match(t) and t.lower() not in _NOT_ENZYMES for t in tokens)
    return enzyme or bool(_GENE_WORDS.search(long_form))


def initials_consistent(short: str, long_form: str) -> bool:
    """True if the short form's letters (trailing digits ignored) are, in order, word initials of the long form.

    Stricter than Schwartz–Hearst, which also matches letters inside words; used so
    that weak definitions (`CTSB = cathepsin B`) cannot suppress a real gene.
    """
    letters = [c.lower() for c in _TRAILING_DIGITS.sub("", short) if c.isalpha()]
    initials = [w[0].lower() for w in re.split(r"[\s\-/]+", long_form) if w and w[0].isalpha()]
    pos = 0
    for c in letters:
        while pos < len(initials) and initials[pos] != c:
            pos += 1
        if pos == len(initials):
            return False
        pos += 1
    return bool(letters)


def adjudicate(
    annotations: pd.DataFrame,
    resource_acronyms: dict[str, str],
    doc_texts: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baseline adjudicator: suppress gene/protein mentions that are not genes.

    For each `gene_protein` row, in order:
      1. If its paper defines the span as an abbreviation, suppress it when the
         long form is not gene-like and its word initials spell the short form
         (`defined_in_document`); otherwise keep it.
      2. Else, if the span is a known resource acronym, suppress (`known_resource_acronym`).
    Other entity types pass through untouched.

    Args:
        annotations: Contract rows.
        resource_acronyms: {abbreviation: resource name}.
        doc_texts: {paper_id: full text} used for in-document definitions; optional.

    Returns:
        (kept, suppressed); suppressed rows carry `_adjudication_reason`.
    """
    doc_defs = {pid: definitions(text) for pid, text in (doc_texts or {}).items()}
    reasons: list[str] = []
    for row in annotations[["paper_id", "span_text", "entity_type"]].itertuples(index=False):
        reason = ""
        if row.entity_type == EntityType.GENE_PROTEIN.value:
            span = row.span_text.strip()
            long_form = doc_defs.get(row.paper_id, {}).get(span)
            if long_form is not None:
                if not is_gene_like(long_form) and initials_consistent(span, long_form):
                    reason = f"defined_in_document: {span} = {long_form}"
            elif span in resource_acronyms:
                reason = f"known_resource_acronym: {span} = {resource_acronyms[span]}"
        reasons.append(reason)
    mask = pd.Series(reasons, index=annotations.index) != ""
    kept = annotations[~mask].copy()
    suppressed = annotations[mask].copy()
    suppressed[ADJUDICATION_REASON_COL] = [r for r in reasons if r]
    logger.info("Adjudication: %d rows in, %d gene_protein suppressed, %d papers with text",
                len(annotations), len(suppressed), len(doc_defs))
    return kept, suppressed
