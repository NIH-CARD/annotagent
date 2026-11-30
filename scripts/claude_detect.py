"""Claude as a stand-alone detector: one prompt per paper, no tools (detector scorecard, reports/detection_scorecard.md).

Calls the local `claude` CLI in print mode (`claude -p`, the user's own login; no API key in this repo) with the
shared detector prompt (`annotagent.linking.llm_detect`, the same one the open-weights LLMs get) and the paper
text on stdin. With `--passages` each paper is instead cut into the same ~200-word passages GLiNER and the
Qwen passage run get (`gliner.chunk_text`), one call per passage with the prompt worded for a passage; mentions are
matched inside their passage only (`llm_detect.passage_spans`) and written as `claude-<model>-passages`. Raw answers are cached per paper in `data/linking/claude/<corpus>/<paper>.json`, so a rerun only
calls Claude for papers without an answer. The mention strings are then mapped to every occurrence in the text
(`detectors.spans_from_strings`) and written as `detections/<corpus>/claude-<model>__default.tsv` + `.meta.json`.

Usage: .venv/bin/python scripts/claude_detect.py --model haiku --workers 8 [--passages]
"""

import argparse
import json
import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from annotagent.eval.detect import SCORE_TYPES
from annotagent.linking.gliner import chunk_text
from annotagent.linking.llm_detect import SCHEMA, papers, passage_spans, system_prompt, write
from annotagent.paths import data_dir

logger = logging.getLogger(__name__)

def ask(item: dict, model: str, effort: str, passage: tuple[int, int, str] | None = None) -> dict:
    """One `claude -p` call for one paper (or one passage of it); caches and returns the CLI's JSON result.

    Args:
        item: Paper from `papers()`.
        model: Claude model alias.
        effort: CLI effort level.
        passage: (index, offset, text) of one passage, or None for the whole paper.
    """
    if passage is None:
        out = data_dir() / "linking" / "claude" / item["corpus"] / f"{item['paper']}.json"
    else:
        out = data_dir() / "linking" / "claude_passages" / item["corpus"] / item["paper"] / f"{passage[0]:04d}.json"
    if out.exists():
        return json.loads(out.read_text())
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--output-format", "json",
           "--system-prompt", system_prompt(item["corpus"], passage=passage is not None),
           "--json-schema", json.dumps(SCHEMA)]
    prompt = ("Article:\n\n" + item["path"].read_text(encoding="utf-8")) if passage is None \
        else "Passage:\n\n" + passage[2]
    t0 = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800)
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
    logger.debug("%s %s: %d mentions, $%.4f, %.0f s", item["corpus"], item["paper"],
                len(res["structured_output"]["entities"]), res.get("total_cost_usd", 0), res["wall_seconds"])
    return res


def main() -> None:
    """Run Claude on every test paper (cached), then write detections and run metadata per corpus."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--passages", type=int, nargs="?", const=200, default=None,
                    help="one call per passage of about this many words (default 200, as GLiNER)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    items = papers()
    if args.passages:
        passages(items, args)
        return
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

def passages(items: list[dict], args) -> None:
    """Per-passage run: one cached call per passage, spans merged per paper, written as claude-<model>-passages."""
    texts = [i["path"].read_text(encoding="utf-8") for i in items]
    units = [chunk_text(t, args.passages) for t in texts]
    jobs = [(k, j) for k, u in enumerate(units) for j in range(len(u))]
    logger.info("%d papers, %d passages", len(items), len(jobs))
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda kj: ask(items[kj[0]], args.model, args.effort,
                                               (kj[1], *units[kj[0]][kj[1]])), jobs))
    per = [[None] * len(u) for u in units]
    for (k, j), r in zip(jobs, results):
        per[k][j] = r
    failed = sum("structured_output" not in r for r in results)
    if failed:
        logger.warning("%d of %d passage calls have no answer; their passages count as empty", failed, len(jobs))
    answers, spans = [], []
    for item, text, unit, res in zip(items, texts, units, per):
        ents = [r["structured_output"]["entities"] if "structured_output" in r else [] for r in res]
        answers.append([e for es in ents for e in es])
        spans.append(passage_spans(text, item["paper"], unit, ents, SCORE_TYPES[item["corpus"]]))
    seconds = {c: sum(r.get("duration_ms", 0) / 1000 for (k, _), r in zip(jobs, results) if items[k]["corpus"] == c)
               for c in ("craft", "gp2_full")}
    cost = {c: sum(r.get("total_cost_usd", 0) for (k, _), r in zip(jobs, results) if items[k]["corpus"] == c)
            for c in ("craft", "gp2_full")}
    n_prompts = {c: sum(len(u) for i, u in zip(items, units) if i["corpus"] == c) for c in ("craft", "gp2_full")}
    write(f"claude-{args.model}-passages", items, answers, seconds,
          {c: {"device": "api", "cost_usd": round(cost[c], 4), "effort": args.effort, "n_prompts": n_prompts[c],
               "passage_words": args.passages,
               "n_failed": sum("structured_output" not in r for (k, _), r in zip(jobs, results)
                               if items[k]["corpus"] == c)} for c in cost},
          spans)
    logger.info("Claude %s passages: $%.2f in total", args.model, sum(cost.values()))


if __name__ == "__main__":
    main()
