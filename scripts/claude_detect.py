"""Claude as a stand-alone detector: one prompt per paper, no tools (detector scorecard, reports/detection_scorecard.md).

Calls the local `claude` CLI in print mode (`claude -p`, the user's own login; no API key in this repo) with the
shared detector prompt (`annotagent.linking.llm_detect`, the same one the open-weights LLMs get) and the paper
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

from annotagent.linking.llm_detect import SCHEMA, papers, system_prompt, write
from annotagent.paths import data_dir

logger = logging.getLogger(__name__)

def ask(item: dict, model: str, effort: str) -> dict:
    """One `claude -p` call for one paper; caches and returns the CLI's JSON result."""
    out = data_dir() / "linking" / "claude" / item["corpus"] / f"{item['paper']}.json"
    if out.exists():
        return json.loads(out.read_text())
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--output-format", "json",
           "--system-prompt", system_prompt(item["corpus"]), "--json-schema", json.dumps(SCHEMA)]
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
    answers = [r["structured_output"]["entities"] if "structured_output" in r else None for r in results]
    seconds = {c: sum(r.get("duration_ms", 0) / 1000 for i, r in zip(items, results) if i["corpus"] == c)
               for c in ("craft", "gp2_full")}
    cost = {c: sum(r.get("total_cost_usd", 0) for i, r in zip(items, results)
                   if i["corpus"] == c and "structured_output" in r) for c in ("craft", "gp2_full")}
    write(f"claude-{args.model}", items, answers, seconds,
          {c: {"device": "api", "cost_usd": round(cost[c], 4), "effort": args.effort} for c in cost})
    logger.info("Claude %s: $%.2f in total", args.model, sum(cost.values()))

if __name__ == "__main__":
    main()
