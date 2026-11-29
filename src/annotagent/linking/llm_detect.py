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


def system_prompt(corpus: str, passage: bool = False) -> str:
    """The system prompt with the corpus's scored types and their long descriptions.

    Args:
        corpus: Corpus whose scored types are listed.
        passage: Word the prompt for one passage of an article instead of the whole article.
    """
    text = SYSTEM.format(defs="\n".join(f"- {t}: {DESCRIPTIONS['long'][t]}" for t in SCORE_TYPES[corpus]))
    if passage:
        text = (text.replace("annotating one scientific article", "annotating one passage of a scientific article")
                .replace("Read the whole article and list", "List")
                .replace("- Include mentions in titles, abstracts, figure and table captions and tables.\n", ""))
    return text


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
          extra: dict[str, dict] | None = None, spans: list[list[dict]] | None = None) -> None:
    """Map answers to spans and write detections + meta per corpus.

    Args:
        name: Detector name used in the file name (e.g. "claude-haiku", "qwen3-30b-a3b").
        items: Papers from `papers()`; entries with no answer have None in `answers`.
        answers: Per paper, the entity list (None if the call failed).
        seconds: Model time per corpus.
        extra: Additional fields for the meta file, per corpus.
        spans: Per paper, detection rows already mapped to the text (passage mode); replaces mapping `answers`.
    """
    for corpus in ("craft", "gp2_full"):
        rows, done = [], 0
        sel = [(i, a, s) for i, a, s in zip(items, answers, spans or [None] * len(items)) if i["corpus"] == corpus]
        for item, ents, mapped in sel:
            if ents is None:
                continue
            done += 1
            rows += mapped if mapped is not None else spans_from_strings(
                item["path"].read_text(encoding="utf-8"), item["paper"], ents, SCORE_TYPES[corpus])
        if done < len(sel):
            logger.warning("%s: %d of %d papers have an answer", corpus, done, len(sel))
        out = data_dir() / "linking" / "detections" / corpus / f"{name}__default.tsv"
        write_tsv(pd.DataFrame(rows, columns=DETECTION_COLUMNS), out)
        meta = {"model": name, "config": "default", "seconds": round(seconds.get(corpus, 0.0), 1), "n_papers": done,
                "n_chars": sum(len(i["path"].read_text(encoding="utf-8")) for i, _, _ in sel), "n_spans": len(rows),
                **(extra or {}).get(corpus, {})}
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
        logger.info("%s %s: %d papers, %d spans", name, corpus, done, len(rows))


def passage_spans(text: str, paper: str, passages: list[tuple[int, str]], answers: list[list[dict]],
                  types: list[str]) -> list[dict]:
    """Map each passage's mention strings to their occurrences inside that passage; merge to paper offsets.

    Args:
        text: The paper's full text (only for checking).
        paper: Paper id.
        passages: [(offset in `text`, passage)] from `gliner.chunk_text`.
        answers: Per passage, the entity list.
        types: Our entity types to keep.

    Returns:
        Detection rows with paper offsets, one per distinct (start, end, type).
    """
    rows, seen = [], set()
    for (off, passage), ents in zip(passages, answers):
        for r in spans_from_strings(passage, paper, ents, types):
            key = (r["char_start"] + off, r["char_end"] + off, r["entity_type"])
            if key in seen:
                continue
            seen.add(key)
            assert text[key[0]:key[1]] == r["span_text"]
            rows.append({**r, "char_start": key[0], "char_end": key[1]})
    return rows


def run(config: dict) -> None:
    """Stage `llm_detect`: one vLLM prompt per paper, or per passage with `passage_words` set (the same
    ~200-word passages GLiNER gets, `gliner.chunk_text`); raw answers cached under `linking/llm_detect/<name>/`.

    Args:
        config: model, name, max_model_len, max_tokens, gpu_memory_utilization, engine, sampling, passage_words.
    """
    from annotagent.linking.gliner import chunk_text
    from annotagent.linking.llm import Generator

    name, items = config["name"], papers()
    words = config.get("passage_words")
    raw_dir = data_dir() / "linking" / "llm_detect" / name
    gen = Generator(config["model"], config.get("max_model_len", 49152), config.get("gpu_memory_utilization", 0.9),
                    **config.get("engine", {}))
    texts = [i["path"].read_text(encoding="utf-8") for i in items]
    units = [chunk_text(t, words) if words else [(0, t)] for t in texts]  # per paper: [(offset, text)]
    flat = [(k, i) for k, u in enumerate(units) for i in range(len(u))]
    header = "Passage:\n\n" if words else "Article:\n\n"
    convs = [[{"role": "system", "content": system_prompt(items[k]["corpus"], passage=bool(words))},
              {"role": "user", "content": header + units[k][i][1]}] for k, i in flat]
    logger.info("%d papers, %d prompts", len(items), len(convs))
    t0 = time.time()
    outputs = gen.chat(convs, [grouped_schema(items[k]["corpus"]) for k, _ in flat],
                       max_tokens=config.get("max_tokens", 12000), **config.get("sampling", {}))
    total = time.time() - t0
    per_paper = [[] for _ in items]
    for (k, _), text in zip(flat, outputs):
        per_paper[k].append(text)
    answers, spans, cuts = [], [], {"craft": 0, "gp2_full": 0}
    for item, text, unit, outs in zip(items, texts, units, per_paper):
        path = raw_dir / item["corpus"] / f"{item['paper']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"outputs": outs, "offsets": [o for o, _ in unit]}))
        parsed = [parse_entities(o) for o in outs]
        cuts[item["corpus"]] += sum(not ok for _, ok in parsed)
        ents = [e for p, _ in parsed for e in p]
        answers.append(ents)
        spans.append(passage_spans(text, item["paper"], unit, [p for p, _ in parsed], SCORE_TYPES[item["corpus"]])
                     if words else None)
    if sum(cuts.values()):
        logger.warning("%d of %d answers were cut off or malformed; complete entities kept", sum(cuts.values()),
                       len(outputs))
    # one batched run for all papers: split its time across corpora by characters
    chars = {c: sum(len(t) for i, t in zip(items, texts) if i["corpus"] == c) for c in ("craft", "gp2_full")}
    seconds = {c: total * n / sum(chars.values()) for c, n in chars.items()}
    n_prompts = {c: sum(len(u) for i, u in zip(items, units) if i["corpus"] == c) for c in ("craft", "gp2_full")}
    write(name, items, answers, seconds,
          {c: {"device": "gpu", "hf_model": config["model"], "n_cut": cuts[c], "n_prompts": n_prompts[c],
               "passage_words": words} for c in ("craft", "gp2_full")},
          spans if words else None)
