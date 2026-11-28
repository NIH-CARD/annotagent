"""Claude as a stand-alone linker: one prompt per paper, IDs from memory, no candidates and no tools.

Same mentions and gold IDs as the linking scorecard (`data/linking/tasks/<corpus>.tsv`: CRAFT test stratum, all of
gp2_full), so the result compares directly with SapBERT and the LLM reranker. Each call gets the paper text and its
distinct (mention, target ontology) pairs, numbered, and returns a CURIE or NONE per number. Calls go through the
local `claude` CLI (`claude -p`, the user's own login; no API key in this repo). Raw answers are cached per paper
in `data/linking/claude_link/<corpus>/<paper>.json`; predictions are written to
`data/linking/predictions/<corpus>/claude-<model>.tsv` for `annotagent link-score`.

Usage: .venv/bin/python scripts/claude_link.py --model haiku --workers 6
"""

import argparse
import json
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from annotagent.io import read_tsv, write_tsv
from annotagent.paths import data_dir

logger = logging.getLogger(__name__)

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["links"],
          "properties": {"links": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["n", "id"],
              "properties": {"n": {"type": "integer"}, "id": {"type": "string"}}}}}}

ONTOLOGIES = {
    "HGNC": "HGNC human gene nomenclature, e.g. HGNC:6407 (LRRK2)",
    "PR": "Protein Ontology, e.g. PR:000013545",
    "MONDO": "MONDO disease ontology, e.g. MONDO:0005180 (Parkinson disease)",
    "CHEBI": "ChEBI chemical entities, e.g. CHEBI:15765 (levodopa)",
    "NCBITaxon": "NCBI Taxonomy, e.g. NCBITaxon:9606 (Homo sapiens), NCBITaxon:10090 (Mus musculus)",
    "GO": "Gene Ontology (any aspect), e.g. GO:0006914 (autophagy)",
    "CL": "Cell Ontology, e.g. CL:0000540 (neuron)",
    "UBERON": "Uberon anatomy ontology, e.g. UBERON:0000955 (brain)",
    "SO": "Sequence Ontology, e.g. SO:0000704 (gene)",
}

SYSTEM = """You are a biomedical curator linking entity mentions in one scientific article to ontology identifiers.

You get the article, then a numbered list of mentions from it, each with the ontology to link it to.
For every number, give the single best identifier as a CURIE in that ontology, using the article's context to
decide what the mention means. If the mention has no matching term in that ontology, or you are not sure of
the exact identifier, answer NONE. Do not invent identifiers.

Ontologies:
{onts}

Answer for every number in the list."""


def tasks(corpus: str) -> pd.DataFrame:
    """Linking task rows scored for this corpus (CRAFT: test stratum only)."""
    t = read_tsv(data_dir() / "linking" / "tasks" / f"{corpus}.tsv")
    return t[t["stratum"] == "test"] if corpus == "craft" else t


def ask(corpus: str, paper: str, items: pd.DataFrame, model: str, effort: str) -> dict:
    """One `claude -p` call for one paper's distinct mentions; caches and returns the CLI's JSON result."""
    out = data_dir() / "linking" / "claude_link" / corpus / f"{paper}.json"
    if out.exists():
        return json.loads(out.read_text())
    text = (data_dir() / "linking" / "texts" / corpus / f"{paper}.txt").read_text(encoding="utf-8")
    onts = "\n".join(f"- {o}: {ONTOLOGIES[o]}" for o in sorted(set(items["target"])))
    listing = "\n".join(f"{i}. {r.span_text} [{r.target}]" for i, r in enumerate(items.itertuples(), 1))
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--output-format", "json",
           "--system-prompt", SYSTEM.format(onts=onts), "--json-schema", json.dumps(SCHEMA)]
    t0 = time.time()
    proc = subprocess.run(cmd, input=f"Article:\n\n{text}\n\nMentions:\n{listing}", capture_output=True, text=True,
                          timeout=1800)
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError:
        logger.error("Claude failed on %s: %s", paper, (proc.stderr or proc.stdout)[:300])
        return {}
    res["wall_seconds"] = round(time.time() - t0, 1)
    if res.get("is_error") or "structured_output" not in res:
        logger.error("Claude error on %s: %s", paper, str(res.get("result", ""))[:300])
        return res
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    logger.info("%s %s: %d mentions, %d answers, $%.4f, %.0f s", corpus, paper, len(items),
                len(res["structured_output"]["links"]), res.get("total_cost_usd", 0), res["wall_seconds"])
    return res


def main() -> None:
    """Link every paper's mentions with Claude (cached), then write predictions per corpus."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--corpora", nargs="+", default=["craft", "gp2_full"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for corpus in args.corpora:
        task = tasks(corpus)
        distinct = {p: g.drop_duplicates(["span_text", "target"]).reset_index(drop=True)
                    for p, g in task.groupby("paper_id")}
        with ThreadPoolExecutor(args.workers) as pool:
            results = dict(zip(distinct, pool.map(lambda p: ask(corpus, p, distinct[p], args.model, args.effort),
                                                  distinct)))
        rows, cost, secs, done = [], 0.0, 0.0, 0
        for paper, items in distinct.items():
            res = results[paper]
            if "structured_output" not in res:
                continue
            done += 1
            cost += res.get("total_cost_usd", 0)
            secs += res.get("duration_ms", 0) / 1000
            answer = {a["n"]: a["id"].strip() for a in res["structured_output"]["links"]}
            chosen = {(r.span_text, r.target): answer.get(i, "NONE") for i, r in enumerate(items.itertuples(), 1)}
            for r in task[task["paper_id"] == paper].itertuples():
                curie = chosen[(r.span_text, r.target)]
                if curie and curie.upper() != "NONE":
                    rows.append({"mention_id": r.mention_id, "method": f"claude-{args.model}", "rank": 1,
                                 "curie": curie, "score": 1.0, "pass": "chosen"})
        if done < len(distinct):
            logger.warning("%s: %d of %d papers have an answer", corpus, done, len(distinct))
        write_tsv(pd.DataFrame(rows, columns=["mention_id", "method", "rank", "curie", "score", "pass"]),
                  data_dir() / "linking" / "predictions" / corpus / f"claude-{args.model}.tsv")
        logger.info("%s: %d papers, %d linked mentions of %d, $%.2f, %.0f s of model time", corpus, done, len(rows),
                    len(task), cost, secs)


if __name__ == "__main__":
    main()
