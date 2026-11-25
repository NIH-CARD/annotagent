"""Recall-oriented GP2 gold standard from blind (unseeded) annotation.

Pipeline (files under `<data>/review/gp2/blind/`):
  1. `chunk_texts`: split each full text (`review/gp2/texts/<paper>.txt`) into section-aligned
     chunks -> `chunks/<paper>.part<k>.txt`, `workitems.json`. Agents annotate each chunk
     without seeing tool output and write `annotations/<paper>.part<k>.json`
     (prompt: `workflows/gp2-blind-annotation.js`).
  2. `load_annotations` + `merge_items` + `candidates`: validate the agents' files (a file whose
     header names another chunk, or whose spans mostly are not in its chunk, is rejected whole:
     parallel agents once overwrote each other's outputs), merge to distinct
     (paper, normalized span, type) items, and list the items the reviewed tool annotations
     do not already cover -> verification candidates (`workflows/gp2-blind-verify.js`).
  3. `build_gold` + `add_hits` + `recall_summary`: gold = reviewed tool items (Nov 19 review:
     `ok`, or right type with wrong ID; re-typed spans only if the blind annotator found them with
     that type) plus verifier-confirmed candidates; recall per source and type.

Units are distinct normalized strings per paper and type, as in the Nov 19 review; recall is
an upper bound because entities found by no source are absent from the gold.
"""

import json
import logging
import math
import re
import unicodedata
from pathlib import Path

import pandas as pd

from annotagent.io import VALIDATION_ERRORS_COL

logger = logging.getLogger(__name__)

TYPES = ("gene_protein", "variant", "resource", "cell_model", "disease", "chemical", "organism",
         "biological_process", "cellular_component", "molecular_function")
# Policy: person/role nouns are not organism mentions (PubTator3 tags them as Homo sapiens).
PERSON_WORDS = frozenset({
    "patient", "patients", "participant", "participants", "person", "persons", "people", "individual",
    "individuals", "subject", "subjects", "woman", "women", "man", "men", "case", "cases", "control",
    "controls", "child", "children", "proband", "probands", "carrier", "carriers", "donor", "donors"})
ANNOTATION_FIELDS = ("span_text", "entity_type", "normalized_id", "n_occurrences", "example_context")
CHECK_FIELDS = ("cand_id", "verdict", "issue", "final_type", "final_id", "reason")
VERIFY_CHUNK = 150
MIN_SPANS_IN_CHUNK = 0.9
SOURCES = ("scilite", "pubtator3")


def norm_span(s: str) -> str:
    """Normalize a span for matching: NFKC, straight apostrophes and hyphens, collapsed spaces, lower case."""
    s = unicodedata.normalize("NFKC", s).replace("’", "'").replace("‐", "-").replace("–", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def _pieces(text: str, max_chars: int) -> list[str]:
    """Sections (starting with '## '), splitting any longer than `max_chars` at blank lines."""
    out = []
    for sec in re.split(r"(?m)^(?=## )", text):
        if not sec.strip():
            continue
        if len(sec) <= max_chars:
            out.append(sec)
            continue
        cur = ""
        for para in re.split(r"(?<=\n)\n", sec):
            if cur and len(cur) + len(para) > max_chars:
                out.append(cur)
                cur = ""
            cur += para
        if cur:
            out.append(cur)
    return out


def chunk_texts(texts: dict[str, str], max_chars: int = 40000) -> list[dict]:
    """Split full texts into balanced, section-aligned chunks.

    Args:
        texts: {paper_id: full text with '## ' section headers}.
        max_chars: Target maximum chunk size.

    Returns:
        Work items {paper_id, chunk, n_chunks, chars, text}, sorted by paper.
    """
    work = []
    for paper in sorted(texts):
        text = texts[paper]
        target = math.ceil(len(text) / max(1, math.ceil(len(text) / max_chars)))
        chunks, cur = [], ""
        for p in _pieces(text, max_chars):
            if cur and len(cur) + len(p) > target * 1.15:
                chunks.append(cur)
                cur = ""
            cur += p
        if cur:
            if chunks and len(cur) < 0.25 * max_chars:  # fold a small tail into the previous chunk
                chunks[-1] += cur
            else:
                chunks.append(cur)
        work += [{"paper_id": paper, "chunk": k, "n_chunks": len(chunks), "chars": len(c), "text": c}
                 for k, c in enumerate(chunks)]
    logger.info("%d chunks over %d papers (max %d chars)", len(work), len(texts),
                max((w["chars"] for w in work), default=0))
    return work


def load_annotations(work: list[dict], ann_dir: Path, chunk_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Read and validate the agents' per-chunk annotation files.

    Args:
        work: Work items (`paper_id`, `chunk`).
        ann_dir: Directory of `<paper>.part<k>.json`.
        chunk_dir: Directory of `<paper>.part<k>.txt`.

    Returns:
        (rows, rejected rows with `_validation_errors`, file-level problems).
    """
    rows, rejected, problems = [], [], []
    for w in work:
        p, k = w["paper_id"], int(w["chunk"])
        path = ann_dir / f"{p}.part{k}.json"
        try:
            doc = json.loads(path.read_text())
            ents = doc["entities"]
        except Exception as exc:  # noqa: BLE001 - any unreadable file is reported, not fatal
            problems.append(f"{p}#{k}: unreadable ({exc})")
            continue
        text = norm_span((chunk_dir / f"{p}.part{k}.txt").read_text())
        recs = [{"paper_id": p, "chunk": str(k), **{c: "" if e.get(c) is None else str(e.get(c)) for c in ANNOTATION_FIELDS}}
                for e in ents]
        in_chunk = [bool(r["span_text"].strip()) and norm_span(r["span_text"]) in text for r in recs]
        if doc.get("paper_id") != p or str(doc.get("chunk")) != str(k):
            problems.append(f"{p}#{k}: header says {doc.get('paper_id')}#{doc.get('chunk')}")
            continue
        if recs and sum(in_chunk) / len(recs) < MIN_SPANS_IN_CHUNK:
            problems.append(f"{p}#{k}: only {sum(in_chunk)}/{len(recs)} spans occur in the chunk")
            continue
        for r, ok in zip(recs, in_chunk):
            errs = [] if ok else ["span not found in chunk text"]
            if r["entity_type"] not in TYPES:
                errs.append(f"unknown type {r['entity_type']!r}")
            (rejected.append({**r, VALIDATION_ERRORS_COL: "; ".join(errs)}) if errs else rows.append(r))
    for msg in problems:
        logger.warning("Blind annotation file rejected: %s", msg)
    df = pd.DataFrame(rows, columns=["paper_id", "chunk", *ANNOTATION_FIELDS])
    logger.info("%d annotation rows from %d files (%d rows rejected, %d files rejected)",
                len(df), len(work) - len(problems), len(rejected), len(problems))
    return df, pd.DataFrame(rejected, columns=[*df.columns, VALIDATION_ERRORS_COL]), problems


def merge_items(rows: pd.DataFrame) -> pd.DataFrame:
    """Merge chunk rows into one item per (paper, normalized span, type), summing occurrences."""
    df = rows.assign(span_norm=rows["span_text"].map(norm_span),
                     n_occurrences=pd.to_numeric(rows["n_occurrences"], errors="coerce").fillna(1).astype(int))
    return (df.groupby(["paper_id", "span_norm", "entity_type"], as_index=False)
              .agg(span_text=("span_text", "first"),
                   normalized_id=("normalized_id", lambda s: ";".join(sorted({x for x in s if x}))),
                   n_occurrences=("n_occurrences", "sum"), example_context=("example_context", "first"),
                   chunks=("chunk", lambda s: ";".join(sorted(set(s))))))


def tool_gold(review: pd.DataFrame) -> pd.DataFrame:
    """Add `span_norm`, `gold_type` (type the span really has, '' if none) and `retyped` to the tool review.

    Args:
        review: `review/gp2/annotation_review.tsv`.

    Returns:
        Copy of the review with the three columns.
    """
    r = review.copy()
    r["span_norm"] = r["span_text"].map(norm_span)
    v, iss = r["final_verdict"], r["final_issue"]
    same = (v == "ok") | ((v == "wrong") & (iss == "wrong_id"))
    r["retyped"] = (v == "wrong") & (iss == "wrong_type")
    gt = r["entity_type"].where(same, "").where(~r["retyped"], r["final_suggested_type"])
    gt = gt.where(gt.isin(TYPES), "")
    r["gold_type"] = gt.where(~((gt == "organism") & r["span_norm"].isin(PERSON_WORDS)), "")
    return r


def candidates(items: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    """Blind items not already covered by a reviewed tool annotation with the same type.

    Args:
        items: Output of `merge_items`.
        review: Output of `tool_gold`.

    Returns:
        Candidates with `cand_id` (c00000…) and `tool_items` (what the tools said about the string).
    """
    keys = {k for k in zip(review["paper_id"], review["span_norm"], review["gold_type"]) if k[2]}
    covered = [k in keys for k in zip(items["paper_id"], items["span_norm"], items["entity_type"])]
    said = {}
    for p, s, src, t, v, i in zip(review["paper_id"], review["span_norm"], review["source"], review["entity_type"],
                                  review["final_verdict"], review["final_issue"]):
        said.setdefault((p, s), []).append(f"{src}:{t}->{v}/{i}")
    cand = items[[not c for c in covered]].copy()
    cand["tool_items"] = ["; ".join(said.get((p, s), [])) for p, s in zip(cand["paper_id"], cand["span_norm"])]
    cand.insert(0, "cand_id", [f"c{i:05d}" for i in range(len(cand))])
    logger.info("%d blind items; %d already covered by reviewed tool items; %d candidates (%d strings no tool found)",
                len(items), sum(covered), len(cand), (cand["tool_items"] == "").sum())
    return cand.reset_index(drop=True)


def verify_work(cand: pd.DataFrame, size: int = VERIFY_CHUNK) -> list[tuple[dict, pd.DataFrame]]:
    """Group candidates per paper into verification chunks of at most `size` rows."""
    out = []
    for p, g in cand.groupby("paper_id", sort=True):
        for k in range(0, len(g), size):
            part = g.iloc[k:k + size]
            out.append(({"p": p, "k": k // size, "n": len(part)}, part))
    return out


def load_checks(work: list[dict], verify_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read the verifiers' `<paper>.part<k>.json` files.

    Args:
        work: Verification work items ({p, k, n}).
        verify_dir: Directory of verifier outputs.

    Returns:
        (one row per cand_id, problems).
    """
    rows, problems = [], []
    for w in work:
        path = verify_dir / f"{w['p']}.part{w['k']}.json"
        try:
            checks = json.loads(path.read_text())["checks"]
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{w['p']}#{w['k']}: unreadable ({exc})")
            continue
        if len(checks) != w["n"]:
            problems.append(f"{w['p']}#{w['k']}: {len(checks)} checks for {w['n']} candidates")
        rows += [{c: str(x.get(c) or "") for c in CHECK_FIELDS} for x in checks]
    for msg in problems:
        logger.warning("Verification problem: %s", msg)
    return pd.DataFrame(rows, columns=list(CHECK_FIELDS)).drop_duplicates("cand_id"), problems


def build_gold(items: pd.DataFrame, checked: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    """Gold items = reviewed tool items + verifier-confirmed candidates.

    Args:
        items: Blind items (`merge_items`).
        checked: Candidates joined with their checks (`verdict`, `final_type`, `final_id`).
        review: Output of `tool_gold`.

    Returns:
        One row per (paper_id, span_norm, entity_type) with span_text, gold_ids, origin, n_occurrences.
    """
    blind_keys = set(zip(items["paper_id"], items["span_norm"], items["entity_type"]))
    gold: dict[tuple, dict] = {}

    def add(key, text, ident, origin, n):
        g = gold.setdefault(key, {"span_text": text, "ids": set(), "origin": set(), "n": 0})
        if ident:
            g["ids"].add(ident)
        g["origin"].add(origin)
        g["n"] = max(g["n"], int(n or 0))

    ids = review["normalized_id"].where(review["final_issue"] != "wrong_id", review["review_suggested_id"])
    n_drop = 0
    for p, s, t, rt, i, txt, n in zip(review["paper_id"], review["span_norm"], review["gold_type"], review["retyped"],
                                      ids, review["span_text"], review["n_occurrences"]):
        if not t:
            continue
        if rt and (p, s, t) not in blind_keys:  # drops fragments, e.g. "Parkinson's" out of "AMP-PD"'s long form
            n_drop += 1
            continue
        add((p, s, t), txt, i, "tool_review", n)
    ok = checked[(checked["verdict"] == "ok") & checked["final_type"].isin(TYPES)]
    for p, s, t, i, txt, n in zip(ok["paper_id"], ok["span_norm"], ok["final_type"], ok["final_id"],
                                  ok["span_text"], ok["n_occurrences"]):
        add((p, s, t), txt, i, "blind_verified", n)
    for p, s, t, n in zip(items["paper_id"], items["span_norm"], items["entity_type"], items["n_occurrences"]):
        if (p, s, t) in gold:
            gold[(p, s, t)]["n"] = max(gold[(p, s, t)]["n"], int(n or 0))
    logger.info("Gold: %d items (%d re-typed tool spans dropped as not confirmed by the blind annotator)",
                len(gold), n_drop)
    return pd.DataFrame([{"paper_id": k[0], "span_norm": k[1], "entity_type": k[2], "span_text": v["span_text"],
                          "gold_ids": ";".join(sorted(v["ids"])), "origin": "+".join(sorted(v["origin"])),
                          "n_occurrences": max(v["n"], 1)} for k, v in gold.items()])


def add_hits(gold: pd.DataFrame, review: pd.DataFrame, items: pd.DataFrame, fulltext_papers: set[str]) -> pd.DataFrame:
    """Flag which sources found each gold item.

    Strict (`<src>`): same string and type. Lenient (`<src>_overlap`): a same-type span of the source
    contains, or is contained in, the gold string (boundary differences).

    Args:
        gold: Output of `build_gold`.
        review: Output of `tool_gold` (all tool items, any verdict).
        items: Blind items.
        fulltext_papers: Papers for which PubTator3 annotated the full text, not just title/abstract.

    Returns:
        Gold with hit columns, `tools_any`, `tools_any_overlap` and `pubtator3_fulltext`.
    """
    g = gold.copy()
    keys = list(zip(g["paper_id"], g["span_norm"], g["entity_type"]))
    for src in SOURCES:
        r = review[review["source"] == src]
        hits = set(zip(r["paper_id"], r["span_norm"], r["entity_type"]))
        g[src] = [k in hits for k in keys]
        spans: dict[tuple, set] = {}
        for p, s, t in hits:
            if len(s) >= 3:
                spans.setdefault((p, t), set()).add(s)
        g[f"{src}_overlap"] = [h or any(x in s or (len(s) >= 3 and s in x) for x in spans.get((p, t), ()))
                               for h, (p, s, t) in zip(g[src], keys)]
    blind_keys = set(zip(items["paper_id"], items["span_norm"], items["entity_type"]))
    g["blind"] = [k in blind_keys for k in keys]
    g["tools_any"] = g["scilite"] | g["pubtator3"]
    g["tools_any_overlap"] = g["scilite_overlap"] | g["pubtator3_overlap"]
    g["pubtator3_fulltext"] = g["paper_id"].isin(fulltext_papers)
    return g


def _summary(df: pd.DataFrame) -> dict:
    w = df["n_occurrences"].astype(int)
    out = {"n_items": len(df), "n_occurrences": int(w.sum())}
    for c in ("scilite", "pubtator3", "tools_any", "scilite_overlap", "pubtator3_overlap", "tools_any_overlap", "blind"):
        out[c] = round(float(df[c].mean()), 3) if len(df) else 0.0
    out["tools_any_occ"] = round(float((df["tools_any"] * w).sum() / w.sum()), 3) if len(df) else 0.0
    tool_origin = df[df["origin"].str.contains("tool_review")]
    out["blind_on_tool_gold"] = round(float(tool_origin["blind"].mean()), 3) if len(tool_origin) else 0.0
    return out


def recall_summary(gold: pd.DataFrame) -> pd.DataFrame:
    """Recall per source and type, on all papers and on PubTator3 full-text papers.

    Args:
        gold: Output of `add_hits`.

    Returns:
        One row per (subset, entity_type), including ALL and 'ALL except resource'.
    """
    rows = []
    for subset, d in (("all papers", gold), ("PubTator3 full-text papers", gold[gold["pubtator3_fulltext"]])):
        rows.append({"subset": subset, "entity_type": "ALL", **_summary(d)})
        rows.append({"subset": subset, "entity_type": "ALL except resource",
                     **_summary(d[d["entity_type"] != "resource"])})
        rows += [{"subset": subset, "entity_type": t, **_summary(x)} for t, x in d.groupby("entity_type")]
    return pd.DataFrame(rows)


def top_misses(gold: pd.DataFrame) -> pd.DataFrame:
    """Gold strings no tool found (lenient), ranked by total occurrences across papers."""
    miss = gold[~gold["tools_any_overlap"]]
    return (miss.assign(n=miss["n_occurrences"].astype(int))
                .groupby(["entity_type", "span_norm"], as_index=False)
                .agg(papers=("paper_id", "nunique"), occurrences=("n", "sum"), example=("span_text", "first"))
                .sort_values("occurrences", ascending=False))
