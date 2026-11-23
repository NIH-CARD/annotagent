"""Download OBO ontologies and build name dictionaries for entity linking.

Each target ontology becomes three tables under `<data>/linking/ontologies/<PREFIX>/`:
  names.tsv    curie, name, scope (label|exact|related|narrow|broad|symbol)
  terms.tsv    curie, label, definition, parents (`;`-separated is_a, same prefix)
  redirect.tsv old curie -> current curie (obsolete `replaced_by` and `alt_id`)
Obsolete terms are excluded from names/terms. HGNC is built from the HGNC complete
set (symbols, names, aliases, previous symbols) instead of an OBO file.

OBO files are cached under `<cache>/ontologies/<name>.obo`; `data-version` is
recorded in `<PREFIX>/version.txt`.
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd
import requests

from annotagent.io import read_tsv, write_tsv
from annotagent.paths import cache_dir, data_dir

logger = logging.getLogger(__name__)

OBO_URL = "https://purl.obolibrary.org/obo/{name}.obo"
# target prefix -> OBO file stem
OBO_ONTOLOGIES = {
    "CHEBI": "chebi", "CL": "cl", "GO": "go", "MONDO": "mondo", "NCBITaxon": "ncbitaxon",
    "PR": "pr", "SO": "so", "UBERON": "uberon",
}
SCOPE_RANK = {"label": 0, "symbol": 0, "exact": 1, "related": 2, "narrow": 3, "broad": 4}
_SYNONYM = re.compile(r'^synonym:\s+"((?:[^"\\]|\\.)*)"\s+(EXACT|RELATED|NARROW|BROAD)')
_DEF = re.compile(r'^def:\s+"((?:[^"\\]|\\.)*)"')


@dataclass
class Term:
    """One OBO term.

    Attributes:
        curie: Term id (`GO:0005634`).
        label: `name:` value.
        synonyms: (text, scope) pairs, scope lower-case.
        definition: `def:` text.
        parents: is_a parent ids.
        obsolete: Whether `is_obsolete: true`.
        replaced_by: `replaced_by:` ids.
        alt_ids: `alt_id:` ids.
    """

    curie: str
    label: str = ""
    synonyms: list[tuple[str, str]] = field(default_factory=list)
    definition: str = ""
    parents: list[str] = field(default_factory=list)
    obsolete: bool = False
    replaced_by: list[str] = field(default_factory=list)
    alt_ids: list[str] = field(default_factory=list)


def ontology_dir(prefix: str) -> Path:
    """Return the output directory for one target ontology."""
    return data_dir() / "linking" / "ontologies" / prefix


def download_obo(name: str, refresh: bool = False) -> Path:
    """Fetch an OBO file unless cached.

    Args:
        name: OBO stem (e.g. `go`).
        refresh: Re-download even if cached.

    Returns:
        Path of the cached file.
    """
    dest = cache_dir() / "ontologies" / f"{name}.obo"
    if dest.exists() and not refresh:
        logger.info("Using cached ontology %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = OBO_URL.format(name=name)
    logger.info("Downloading %s", url)
    tmp = dest.with_suffix(".obo.part")
    with requests.get(url, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    logger.info("Saved %s (%d bytes)", dest, dest.stat().st_size)
    return dest


def _unescape(text: str) -> str:
    return text.replace('\\"', '"').replace("\\\\", "\\")


def parse_obo(path: Path) -> tuple[str, Iterator[Term]]:
    """Stream the [Term] stanzas of an OBO file.

    Args:
        path: OBO file.

    Returns:
        (data-version, iterator of Term).
    """
    version = ""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("data-version:"):
                version = line.split(":", 1)[1].strip()
            if line.startswith("["):
                break

    def terms() -> Iterator[Term]:
        term: Term | None = None
        in_term = False
        with path.open(encoding="utf-8") as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if line.startswith("["):
                    if term is not None:
                        yield term
                    term, in_term = None, line == "[Term]"
                    continue
                if not in_term or not line or line.startswith("!"):
                    continue
                key, _, value = line.partition(": ")
                value = value.split(" ! ")[0].strip() if key in ("is_a", "replaced_by", "alt_id") else value
                if key == "id":
                    term = Term(curie=value.strip())
                elif term is None:
                    continue
                elif key == "name":
                    term.label = value.strip()
                elif key == "synonym":
                    m = _SYNONYM.match(line)
                    if m:
                        term.synonyms.append((_unescape(m.group(1)), m.group(2).lower()))
                elif key == "def":
                    m = _DEF.match(line)
                    term.definition = _unescape(m.group(1)) if m else ""
                elif key == "is_a":
                    term.parents.append(value.split()[0])
                elif key == "is_obsolete":
                    term.obsolete = value.strip() == "true"
                elif key == "replaced_by":
                    term.replaced_by.append(value.split()[0])
                elif key == "alt_id":
                    term.alt_ids.append(value.split()[0])
            if term is not None:
                yield term

    return version, terms()


def build_from_obo(prefix: str, obo_path: Path) -> dict[str, int]:
    """Write names/terms/redirect tables for one OBO ontology.

    Only terms whose id starts with `<prefix>:` are kept (OBO files embed terms
    from other ontologies).

    Args:
        prefix: Target prefix (e.g. `GO`).
        obo_path: The ontology's OBO file.

    Returns:
        Counts: terms, names, obsolete, redirects.
    """
    version, terms = parse_obo(obo_path)
    names, rows, redirect = [], [], []
    n_obsolete = 0
    for t in terms:
        if not t.curie.startswith(prefix + ":"):
            continue
        if t.obsolete:
            n_obsolete += 1
            if len(t.replaced_by) == 1:
                redirect.append((t.curie, t.replaced_by[0]))
            continue
        redirect.extend((alt, t.curie) for alt in t.alt_ids)
        if t.label:
            names.append((t.curie, t.label, "label"))
        names.extend((t.curie, text, scope) for text, scope in t.synonyms)
        parents = [p for p in t.parents if p.startswith(prefix + ":")]
        rows.append((t.curie, t.label, t.definition[:500], ";".join(parents)))
    return _write(prefix, version, names, rows, redirect, n_obsolete)


def build_hgnc(hgnc_df: pd.DataFrame, version: str) -> dict[str, int]:
    """Write names/terms tables for HGNC (approved genes).

    Args:
        hgnc_df: Output of `annotagent.resources.hgnc.load`.
        version: Version label (e.g. retrieval date).

    Returns:
        Counts as in `build_from_obo`.
    """
    names, rows = [], []
    for r in hgnc_df.itertuples(index=False):
        names.append((r.hgnc_id, r.symbol, "symbol"))
        names.append((r.hgnc_id, r.name, "exact"))
        for field_value, scope in ((r.alias_symbol, "exact"), (r.prev_symbol, "related")):
            names.extend((r.hgnc_id, v.strip(), scope) for v in field_value.split("|") if v.strip())
        rows.append((r.hgnc_id, r.symbol, r.name, ""))
    return _write("HGNC", version, names, rows, [], 0)


def _write(prefix, version, names, rows, redirect, n_obsolete) -> dict[str, int]:
    out = ontology_dir(prefix)
    write_tsv(pd.DataFrame(names, columns=["curie", "name", "scope"]).drop_duplicates(), out / "names.tsv")
    write_tsv(pd.DataFrame(rows, columns=["curie", "label", "definition", "parents"]), out / "terms.tsv")
    write_tsv(pd.DataFrame(redirect, columns=["old", "new"]).drop_duplicates("old"), out / "redirect.tsv")
    (out / "version.txt").write_text(version + "\n")
    counts = {"terms": len(rows), "names": len(names), "obsolete": n_obsolete, "redirects": len(redirect)}
    logger.info("%s (%s): %s", prefix, version or "no data-version", counts)
    return counts


@dataclass
class Ontology:
    """Loaded tables of one target ontology.

    Attributes:
        prefix: Target prefix.
        names: names.tsv rows.
        terms: terms.tsv indexed by curie.
        redirect: old curie -> current curie.
    """

    prefix: str
    names: pd.DataFrame
    terms: pd.DataFrame
    redirect: dict[str, str]

    def current(self, curie: str) -> str:
        """Follow redirects (up to 5 hops) to a current term id."""
        for _ in range(5):
            if curie not in self.redirect:
                return curie
            curie = self.redirect[curie]
        return curie

    def ancestors(self, curie: str, max_hops: int = 3) -> set[str]:
        """Return is_a ancestors within `max_hops`."""
        out, frontier = set(), {curie}
        parents = self.terms["parents"]
        for _ in range(max_hops):
            nxt = set()
            for c in frontier:
                if c in parents.index:
                    nxt.update(p for p in parents.at[c].split(";") if p)
            nxt -= out
            out |= nxt
            frontier = nxt
        return out


def load(prefix: str) -> Ontology:
    """Load one ontology's tables built by `build_from_obo` / `build_hgnc`.

    Args:
        prefix: Target prefix.

    Returns:
        Ontology.

    Raises:
        FileNotFoundError: If the tables were not built.
    """
    d = ontology_dir(prefix)
    if not (d / "names.tsv").exists():
        raise FileNotFoundError(f"No dictionary for {prefix} in {d}; run `annotagent ontologies`")
    terms = read_tsv(d / "terms.tsv").set_index("curie", drop=False)
    redirect = read_tsv(d / "redirect.tsv")
    return Ontology(prefix, read_tsv(d / "names.tsv"), terms, dict(zip(redirect["old"], redirect["new"])))
