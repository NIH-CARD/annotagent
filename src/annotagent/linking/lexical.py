"""Dictionary linkers: exact match (SchemaLink-equivalent) and a multi-pass sieve.

Both look a mention up in the target ontology's names (labels and all synonym
scopes) and return every matching term, ranked by best name scope (label/symbol,
exact, related, narrow, broad) then by id, like SchemaLink's SQLite grounding.

`exact`: case-insensitive, whitespace-collapsed match only.
`sieve`: passes tried in order until one matches (after D'Souza & Ng, 2015):
  1 exact
  2 abbreviation: the span is a short form defined in the same paper
    (Schwartz–Hearst), so its long form is looked up with passes 1, 3–5
  3 punctuation/Greek normalization (`IL-6` = `IL 6`, `α` = `alpha`, `'s` dropped)
  4 singular (last token: `-ies` -> `-y`, `-s` dropped)
  5 word order ignored

Predictions: mention_id, method, rank, curie, score (score = 1 / (1 + scope rank)),
plus `pass` for the sieve.
"""

import logging
import re
import unicodedata
from typing import Callable

import pandas as pd

from annotagent.resources.ontology import SCOPE_RANK, Ontology
from annotagent.rules.abbreviations import definitions

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = ["mention_id", "method", "rank", "curie", "score", "pass"]
_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "κ": "kappa",
          "λ": "lambda", "μ": "mu", "σ": "sigma", "τ": "tau", "ω": "omega"}
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def norm_exact(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return " ".join(text.lower().split())


def norm_punct(text: str) -> str:
    """Also spell out Greek letters, drop possessive `'s`, and turn punctuation into spaces."""
    text = "".join(_GREEK.get(ch, ch) for ch in text.lower())
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"'s\b", "", text)
    return " ".join(_NON_ALNUM.sub(" ", text).split())


def _singular(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def norm_singular(text: str) -> str:
    """Punctuation-normalized with the last token singularized."""
    tokens = norm_punct(text).split()
    return " ".join(tokens[:-1] + [_singular(tokens[-1])]) if tokens else ""


def norm_bag(text: str) -> str:
    """Singular-normalized tokens, sorted (word order ignored)."""
    return " ".join(sorted(norm_singular(text).split()))


PASSES: list[tuple[str, Callable[[str], str]]] = [
    ("exact", norm_exact), ("punct", norm_punct), ("singular", norm_singular), ("bag", norm_bag),
]


class NameIndex:
    """Normalized-name -> [(scope rank, curie)] indexes of one ontology, built lazily per pass."""

    def __init__(self, onto: Ontology):
        """Wrap an ontology.

        Args:
            onto: Loaded ontology tables.
        """
        self.onto = onto
        self._indexes: dict[str, dict[str, dict[str, int]]] = {}

    def index(self, pass_name: str) -> dict[str, dict[str, int]]:
        """Return {normalized name: {curie: best scope rank}} for a pass."""
        if pass_name not in self._indexes:
            fn = dict(PASSES)[pass_name]
            idx: dict[str, dict[str, int]] = {}
            for c, name, scope in zip(self.onto.names["curie"], self.onto.names["name"], self.onto.names["scope"]):
                key = fn(name)
                if not key:
                    continue
                rank = SCOPE_RANK.get(scope, 4)
                slot = idx.setdefault(key, {})
                if rank < slot.get(c, 99):
                    slot[c] = rank
            self._indexes[pass_name] = idx
            logger.info("%s: built %s index with %d keys", self.onto.prefix, pass_name, len(idx))
        return self._indexes[pass_name]

    def lookup(self, text: str, pass_name: str) -> list[tuple[str, int]]:
        """Return [(curie, scope rank)] sorted by rank then curie."""
        hits = self.index(pass_name).get(dict(PASSES)[pass_name](text), {})
        return sorted(hits.items(), key=lambda kv: (kv[1], kv[0]))


def _rows(mention_id: str, method: str, hits: list[tuple[str, int]], pass_name: str) -> list[dict]:
    return [{"mention_id": mention_id, "method": method, "rank": i + 1, "curie": c,
             "score": round(1 / (1 + r), 3), "pass": pass_name} for i, (c, r) in enumerate(hits)]


def link_exact(task: pd.DataFrame, indexes: dict[str, NameIndex]) -> pd.DataFrame:
    """Exact-match linker.

    Args:
        task: Linking task table.
        indexes: {target prefix: NameIndex}.

    Returns:
        Predictions (mentions with no match have no rows).
    """
    cache: dict[tuple[str, str], list] = {}
    rows = []
    for r in task.itertuples(index=False):
        key = (r.target, r.span_text)
        if key not in cache:
            cache[key] = indexes[r.target].lookup(r.span_text, "exact") if r.target in indexes else []
        rows.extend(_rows(r.mention_id, "exact", cache[key], "exact"))
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def link_sieve(task: pd.DataFrame, indexes: dict[str, NameIndex], texts: dict[str, str],
               method: str = "sieve") -> pd.DataFrame:
    """Multi-pass sieve linker (see module docstring).

    Args:
        task: Linking task table.
        indexes: {target prefix: NameIndex}.
        texts: {paper_id: full text}, for in-document abbreviation definitions.
        method: Method name to record (e.g. `gen_sieve` when `span_text` holds generated names).

    Returns:
        Predictions with the pass that matched.
    """
    abbrevs: dict[str, dict[str, str]] = {}
    cache: dict[tuple[str, str], tuple[list, str]] = {}

    def lexical(target: str, text: str) -> tuple[list, str]:
        key = (target, text)
        if key not in cache:
            cache[key] = ([], "")
            for pass_name, _ in PASSES:
                hits = indexes[target].lookup(text, pass_name)
                if hits:
                    cache[key] = (hits, pass_name)
                    break
        return cache[key]

    rows = []
    for r in task.itertuples(index=False):
        if r.target not in indexes:
            continue
        hits, pass_name = indexes[r.target].lookup(r.span_text, "exact"), "exact"
        if not hits:
            if r.paper_id not in abbrevs:
                abbrevs[r.paper_id] = definitions(texts.get(r.paper_id, ""))
            long_form = abbrevs[r.paper_id].get(r.span_text.strip())
            if long_form:
                hits, used = lexical(r.target, long_form)
                pass_name = f"abbrev+{used}" if hits else ""
            if not hits:
                hits, pass_name = lexical(r.target, r.span_text)
        rows.extend(_rows(r.mention_id, method, hits, pass_name))
    out = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    logger.info("%s: matched %d of %d mentions; by pass %s", method, out["mention_id"].nunique(), len(task),
                out.drop_duplicates("mention_id")["pass"].value_counts().to_dict())
    return out
