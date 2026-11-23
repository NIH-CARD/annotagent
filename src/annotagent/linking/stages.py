"""GPU stages of the linking comparison, driven by YAML configs (`configs/linking/`).

Stages, run in this order (each reads what the previous wrote under `<data>/linking/`):
  gen      LLM writes a standard term name per mention  -> generated/<corpus>.tsv
  sapbert  SapBERT search (span, long form, generated name); dictionary grounding
           of generated names (`gen_sieve`); candidate lists for reranking
           -> predictions/<corpus>/{sapbert,sapbert_abbrev,gen_sapbert,gen_sieve}.tsv,
              candidates/<corpus>.tsv
  rerank   LLM picks among candidates                    -> predictions/<corpus>/llm_rerank.tsv

Config keys: stage, model, corpora (list), and optional stage parameters
(batch_size, max_model_len, gpu_memory_utilization, max_candidates).
Paths come from `ANNOTAGENT_DATA_DIR`, so the same config runs locally or in a pod.
"""

import logging

import pandas as pd

from annotagent.io import read_tsv, write_tsv
from annotagent.linking import lexical
from annotagent.paths import data_dir
from annotagent.resources import ontology

logger = logging.getLogger(__name__)

# candidate sources for reranking: (predictions file stem, how many of its top terms)
CANDIDATE_SOURCES = [("sapbert_abbrev", 10), ("sieve", 5), ("gen_sieve", 5), ("gen_sapbert", 5), ("sapbert", 5)]


def _ldir():
    return data_dir() / "linking"


def _task(corpus: str) -> pd.DataFrame:
    return read_tsv(_ldir() / "tasks" / f"{corpus}.tsv")


def build_candidates(corpus: str) -> pd.DataFrame:
    """Merge top terms of several methods into one ordered candidate list per mention."""
    rows = []
    for stem, k in CANDIDATE_SOURCES:
        path = _ldir() / "predictions" / corpus / f"{stem}.tsv"
        if not path.exists():
            logger.warning("Candidate source %s missing for %s", stem, corpus)
            continue
        p = read_tsv(path)
        p = p[p["rank"].astype(int) <= k]
        rows.append(p[["mention_id", "curie"]].assign(src=stem, src_rank=p["rank"].astype(int)))
    allc = pd.concat(rows, ignore_index=True)
    order = {stem: i for i, (stem, _) in enumerate(CANDIDATE_SOURCES)}
    allc["key"] = allc["src_rank"] * 10 + allc["src"].map(order)
    allc = allc.sort_values(["mention_id", "key"]).drop_duplicates(["mention_id", "curie"])
    allc["rank"] = allc.groupby("mention_id").cumcount() + 1
    return allc[["mention_id", "rank", "curie", "src"]]


def candidate_info(curies: set[str], targets: set[str]) -> dict[str, dict]:
    """Label, up to 4 synonyms and definition for each candidate term."""
    info = {}
    for t in targets:
        onto = ontology.load(t)
        terms = onto.terms[onto.terms["curie"].isin(curies)]
        names = onto.names[onto.names["curie"].isin(curies) & (onto.names["scope"] != "label")]
        syn = names.groupby("curie")["name"].apply(list).to_dict()
        for r in terms.itertuples(index=False):
            info[r.curie] = {"label": r.label or r.curie, "synonyms": syn.get(r.curie, []),
                             "definition": r.definition}
    return info


def run(config: dict) -> None:
    """Run one stage.

    Args:
        config: Parsed YAML config (see module docstring).
    """
    stage, model = config["stage"], config["model"]
    corpora = config.get("corpora", ["gp2", "craft"])
    if stage == "gen":
        from annotagent.linking.llm import Generator, run_gen

        gen = Generator(model, config.get("max_model_len", 4096), config.get("gpu_memory_utilization", 0.9))
        for corpus in corpora:
            write_tsv(run_gen(_task(corpus), gen), _ldir() / "generated" / f"{corpus}.tsv")
    elif stage == "sapbert":
        from annotagent.linking.sapbert import SapBERT, run as run_sapbert, write_all

        encoder = SapBERT(model, batch_size=config.get("batch_size", 1024))
        for corpus in corpora:
            task = _task(corpus)
            targets = sorted(set(task["target"]))
            gen_path = _ldir() / "generated" / f"{corpus}.tsv"
            gen_names = read_tsv(gen_path) if gen_path.exists() else None
            names = {t: ontology.load(t).names for t in targets}
            preds = run_sapbert(task, names, encoder, gen_names)
            if gen_names is not None:
                gen_task = task.drop(columns="span_text").merge(
                    gen_names.rename(columns={"gen_name": "span_text"}), on="mention_id")
                gen_task = gen_task[gen_task["span_text"] != ""]
                indexes = {t: lexical.NameIndex(ontology.load(t)) for t in targets}
                preds["gen_sieve"] = lexical.link_sieve(gen_task, indexes, {}, method="gen_sieve")
            write_all(preds, _ldir() / "predictions" / corpus)
            write_tsv(build_candidates(corpus), _ldir() / "candidates" / f"{corpus}.tsv")
    elif stage == "rerank":
        from annotagent.linking.llm import Generator, run_rerank

        gen = Generator(model, config.get("max_model_len", 8192), config.get("gpu_memory_utilization", 0.9))
        for corpus in corpora:
            task, cands = _task(corpus), read_tsv(_ldir() / "candidates" / f"{corpus}.tsv")
            info = candidate_info(set(cands["curie"]), set(task["target"]))
            preds = run_rerank(task, cands, info, gen, config.get("max_candidates", 20))
            write_tsv(preds, _ldir() / "predictions" / corpus / "llm_rerank.tsv")
    else:
        raise ValueError(f"Unknown stage {stage!r}")
