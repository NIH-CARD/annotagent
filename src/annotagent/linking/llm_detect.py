"""An LLM as a stand-alone detector: one prompt per paper, entity strings back (detector scorecard).

The prompt and type definitions are shared by every LLM detector so their scores compare: Claude via the
`claude` CLI (`scripts/claude_detect.py`, flat `SCHEMA` list of {text, type}) and open-weights models via vLLM
(`run`, stage `llm_detect`). Open models answer in the grouped form `{type: [mentions]}` (`grouped_schema`): the
type names are fixed keys and each mention is a bare string, about a third of the tokens, which matters because
long entity lists are where open models run out of output or start repeating themselves. The returned (mention, type) strings are mapped to every word-bounded occurrence in the text
(`detectors.spans_from_strings`) and written as `detections/<corpus>/<name>__default.tsv` + `.meta.json`.

Papers: CRAFT test and GP2 test (the GP2 dev papers excluded), as for every detector.
vLLM is imported inside functions only.
"""

import json
import logging
import re
import time
from pathlib import Path

import pandas as pd

from annotagent.eval.detect import SCORE_TYPES, gp2_dev_papers
from annotagent.io import write_tsv
from annotagent.linking.detectors import DESCRIPTIONS, DETECTION_COLUMNS, spans_from_strings
from annotagent.paths import data_dir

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


def grouped_schema(corpus: str) -> dict:
    """JSON schema {type: [mention, ...]} with one required key per scored type of the corpus."""
    types = SCORE_TYPES[corpus]
    return {"type": "object", "additionalProperties": False, "required": types,
            "properties": {t: {"type": "array", "items": {"type": "string"}} for t in types}}


def system_prompt(corpus: str) -> str:
    """The system prompt with the corpus's scored types and their long descriptions."""
    return SYSTEM.format(defs="\n".join(f"- {t}: {DESCRIPTIONS['long'][t]}" for t in SCORE_TYPES[corpus]))


def papers() -> list[dict]:
    """CRAFT test and GP2 test papers (dev papers excluded), with their text paths."""
    root = data_dir() / "linking" / "texts"
    m = pd.read_csv(data_dir() / "corpus" / "craft" / "manifest.tsv", sep="\t", dtype=str)
    craft = sorted(m[m["split"] == "test"]["paper_id"])
    gp2_all = sorted(p.stem for p in (root / "gp2_full").glob("*.txt"))
    gp2 = sorted(set(gp2_all) - gp2_dev_papers(gp2_all))
    return [{"corpus": c, "paper": p, "path": root / c / f"{p}.txt"} for c, ps in (("craft", craft), ("gp2_full", gp2))
            for p in ps]


def parse_entities(text: str) -> tuple[list[dict], bool]:
    """Read the entity list from a JSON answer (flat or grouped); if it was cut off, keep every complete entity.

    Args:
        text: Raw model output, either {"entities": [{text, type}]} or {type: [mention, ...]}.

    Returns:
        (entities as [{text, type}], complete): complete is False when the JSON had to be salvaged.
    """
    try:
        data = json.loads(text)
        if "entities" in data:
            return data["entities"], True
        return [{"text": m, "type": t} for t, ms in data.items() for m in ms], True
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        pass
    if '"entities"' not in text[:40]:  # grouped: walk the complete strings; a string followed by ":" is a type key
        ents, typ = [], None
        for m in re.finditer(r'"((?:[^"\\]|\\.)*)"(\s*:)?', text):
            value = json.loads(f'"{m.group(1)}"')
            if m.group(2):
                typ = value
            elif typ is not None and m.end() < len(text):  # a string cut at the very end may be incomplete
                ents.append({"text": value, "type": typ})
        return ents, False
    else:
        found = re.findall(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"type"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', text)
        return [{"text": json.loads(f'"{t}"'), "type": json.loads(f'"{y}"')} for t, y in found], False


def write(name: str, items: list[dict], answers: list[list[dict]], seconds: dict[str, float],
          extra: dict[str, dict] | None = None) -> None:
    """Map answers to spans and write detections + meta per corpus.

    Args:
        name: Detector name used in the file name (e.g. "claude-haiku", "qwen3-30b-a3b").
        items: Papers from `papers()`; entries with no answer have None in `answers`.
        answers: Per paper, the entity list (None if the call failed).
        seconds: Model time per corpus.
        extra: Additional fields for the meta file, per corpus.
    """
    for corpus in ("craft", "gp2_full"):
        rows, done = [], 0
        sel = [(i, a) for i, a in zip(items, answers) if i["corpus"] == corpus]
        for item, ents in sel:
            if ents is None:
                continue
            done += 1
            rows += spans_from_strings(item["path"].read_text(encoding="utf-8"), item["paper"], ents,
                                       SCORE_TYPES[corpus])
        if done < len(sel):
            logger.warning("%s: %d of %d papers have an answer", corpus, done, len(sel))
        out = data_dir() / "linking" / "detections" / corpus / f"{name}__default.tsv"
        write_tsv(pd.DataFrame(rows, columns=DETECTION_COLUMNS), out)
        meta = {"model": name, "config": "default", "seconds": round(seconds.get(corpus, 0.0), 1), "n_papers": done,
                "n_chars": sum(len(i["path"].read_text(encoding="utf-8")) for i, _ in sel), "n_spans": len(rows),
                **(extra or {}).get(corpus, {})}
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
        logger.info("%s %s: %d papers, %d spans", name, corpus, done, len(rows))


def run(config: dict) -> None:
    """Stage `llm_detect`: one vLLM prompt per paper; raw answers cached under `linking/llm_detect/<name>/`.

    Args:
        config: model, name, max_model_len, max_tokens, gpu_memory_utilization.
    """
    from annotagent.linking.llm import Generator

    name, items = config["name"], papers()
    raw_dir = data_dir() / "linking" / "llm_detect" / name
    gen = Generator(config["model"], config.get("max_model_len", 49152), config.get("gpu_memory_utilization", 0.9),
                    **config.get("engine", {}))
    convs = [[{"role": "system", "content": system_prompt(i["corpus"])},
              {"role": "user", "content": "Article:\n\n" + i["path"].read_text(encoding="utf-8")}] for i in items]
    t0 = time.time()
    outputs = gen.chat(convs, [grouped_schema(i["corpus"]) for i in items], max_tokens=config.get("max_tokens", 12000),
                       **config.get("sampling", {}))
    total = time.time() - t0
    answers, cut = [], 0
    for item, text in zip(items, outputs):
        path = raw_dir / item["corpus"] / f"{item['paper']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"output": text}))
        ents, complete = parse_entities(text)
        cut += not complete
        answers.append(ents)
    if cut:
        logger.warning("%d of %d answers were cut off or malformed; complete entities kept", cut, len(items))
    # one batched run for all papers: split its time across corpora by characters
    chars = {c: sum(len(i["path"].read_text(encoding="utf-8")) for i in items if i["corpus"] == c)
             for c in ("craft", "gp2_full")}
    seconds = {c: total * n / sum(chars.values()) for c, n in chars.items()}
    cuts = {c: sum(1 for i, t in zip(items, outputs) if i["corpus"] == c and not parse_entities(t)[1])
            for c in ("craft", "gp2_full")}
    write(name, items, answers, seconds,
          {c: {"device": "gpu", "hf_model": config["model"], "n_cut": cuts[c]} for c in ("craft", "gp2_full")})
