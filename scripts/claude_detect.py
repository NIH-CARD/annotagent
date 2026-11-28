"""Claude as a stand-alone detector: one prompt per paper, no tools (detector scorecard, reports/detection_scorecard.md).

Calls the local `claude` CLI in print mode (`claude -p`, the user's own login; no API key in this repo) with a
fixed system prompt holding the type definitions (the same `DESCRIPTIONS["long"]` OpenBioNER gets) and the paper
text on stdin. Raw answers are cached per paper in `data/linking/claude/<corpus>/<paper>.json`, so a rerun only
calls Claude for papers without an answer. The mention strings are then mapped to every occurrence in the text
(`detectors.spans_from_strings`) and written as `detections/<corpus>/claude-<model>__default.tsv` + `.meta.json`.

Usage: .venv/bin/python scripts/claude_detect.py --model haiku --workers 8
"""

import argparse
import json
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from annotagent.eval.detect import SCORE_TYPES, gp2_dev_papers
from annotagent.io import write_tsv
from annotagent.linking.detectors import DESCRIPTIONS, DETECTION_COLUMNS, spans_from_strings
from annotagent.paths import PROJECT_ROOT, data_dir

logger = logging.getLogger(__name__)

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["entities"],
          "properties": {"entities": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["text", "type"],
              "properties": {"text": {"type": "string"}, "type": {"type": "string"}}}}}}

SYSTEM = """You are a biomedical curator annotating one scientific article for named entities.

Entity types (use exactly these type names):
{defs}

Instructions:
- Read the whole article and list every distinct entity mention of these types.
- Copy each mention exactly as it is written in the text (same characters, case and spacing), so it can be
  found in the text by exact search. Do not normalise, expand or correct it.
- List each distinct (mention, type) pair once, even if it occurs many times.
- List abbreviations and their full forms as separate mentions (e.g. "PD" and "Parkinson's disease").
- Include mentions in titles, abstracts, figure and table captions and tables.
- Only specific entities: skip generic words ("gene", "protein", "patients", "cells") unless the text uses them
  to name a specific entity of one of the types.
- Give the most specific type that applies; a string can have two types only if the text uses it both ways."""


def papers() -> list[dict]:
    """CRAFT test and GP2 test papers (dev papers excluded, as for every detector)."""
    root = data_dir() / "linking" / "texts"
    m = pd.read_csv(PROJECT_ROOT / "data/corpus/craft/manifest.tsv", sep="\t", dtype=str)
    craft = sorted(m[m["split"] == "test"]["paper_id"])
    gp2_all = sorted(p.stem for p in (root / "gp2_full").glob("*.txt"))
    gp2 = sorted(set(gp2_all) - gp2_dev_papers(gp2_all))
    return [{"corpus": c, "paper": p, "path": root / c / f"{p}.txt"} for c, ps in (("craft", craft), ("gp2_full", gp2))
            for p in ps]


def ask(item: dict, model: str, effort: str) -> dict:
    """One `claude -p` call for one paper; caches and returns the CLI's JSON result."""
    out = data_dir() / "linking" / "claude" / item["corpus"] / f"{item['paper']}.json"
    if out.exists():
        return json.loads(out.read_text())
    defs = "\n".join(f"- {t}: {DESCRIPTIONS['long'][t]}" for t in SCORE_TYPES[item["corpus"]])
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--output-format", "json",
           "--system-prompt", SYSTEM.format(defs=defs), "--json-schema", json.dumps(SCHEMA)]
    t0 = time.time()
    proc = subprocess.run(cmd, input="Article:\n\n" + item["path"].read_text(encoding="utf-8"),
                          capture_output=True, text=True, timeout=1800)
    try:
        res = json.loads(proc.stdout)
    except json.JSONDecodeError:
        logger.error("Claude failed on %s: %s", item["paper"], (proc.stderr or proc.stdout)[:300])
        return {}
    res["wall_seconds"] = round(time.time() - t0, 1)
    if res.get("is_error") or "structured_output" not in res:
        logger.error("Claude error on %s: %s", item["paper"], str(res.get("result", ""))[:300])
        return res
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    logger.info("%s %s: %d mentions, $%.4f, %.0f s", item["corpus"], item["paper"],
                len(res["structured_output"]["entities"]), res.get("total_cost_usd", 0), res["wall_seconds"])
    return res


def main() -> None:
    """Run Claude on every test paper (cached), then write detections and run metadata per corpus."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    items = papers()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda i: ask(i, args.model, args.effort), items))
    for corpus in ("craft", "gp2_full"):
        rows, cost, secs, done = [], 0.0, 0.0, 0
        for item, res in zip(items, results):
            if item["corpus"] != corpus or "structured_output" not in res:
                continue
            done += 1
            cost += res.get("total_cost_usd", 0)
            secs += res.get("duration_ms", 0) / 1000
            rows += spans_from_strings(item["path"].read_text(encoding="utf-8"), item["paper"],
                                       res["structured_output"]["entities"], SCORE_TYPES[corpus])
        n = sum(i["corpus"] == corpus for i in items)
        if done < n:
            logger.warning("%s: %d of %d papers have an answer", corpus, done, n)
        out = data_dir() / "linking" / "detections" / corpus / f"claude-{args.model}__default.tsv"
        write_tsv(pd.DataFrame(rows, columns=DETECTION_COLUMNS), out)
        texts = [i["path"] for i in items if i["corpus"] == corpus]
        meta = {"model": f"claude-{args.model}", "config": "default", "seconds": round(secs, 1), "n_papers": done,
                "n_chars": sum(len(p.read_text(encoding="utf-8")) for p in texts), "device": "api",
                "n_spans": len(rows), "cost_usd": round(cost, 4), "effort": args.effort}
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
        logger.info("%s: %d papers, %d spans, $%.2f, %.0f s of model time", corpus, done, len(rows), cost, secs)


if __name__ == "__main__":
    main()
