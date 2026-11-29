"""GPU stages of the linking comparison, driven by YAML configs (`configs/linking/`).

Stages, run in this order (each reads what the previous wrote under `<data>/linking/`):
  gen      LLM writes a standard term name per mention  -> generated/<corpus>.tsv
  sapbert  SapBERT search (span, long form, generated name); dictionary grounding
           of generated names (`gen_sieve`); candidate lists for reranking
           -> predictions/<corpus>/{sapbert,sapbert_abbrev,gen_sapbert,gen_sieve}.tsv,
              candidates/<corpus>.tsv
  rerank   LLM picks among candidates                    -> predictions/<corpus>/llm_rerank.tsv
  krissbert  KRISSBERT re-ranks the same candidates by prototype similarity
           -> predictions/<corpus>/krissbert_{names,names_craft}.tsv
  gliner   (detection, not linking) GLiNER spans over full texts per model and label wording
           -> detections/<corpus>/<model>__<wording>.tsv; scored by `annotagent detect-score`

Config keys: stage, model, corpora (list), and optional stage parameters
(batch_size, max_model_len, gpu_memory_utilization, max_candidates).
Paths come from `ANNOTAGENT_DATA_DIR`, so the same config runs locally or in a pod.
"""

import json
import logging
import time

import numpy as np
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
    stage, model = config["stage"], config.get("model")
    corpora = config.get("corpora", ["gp2", "craft"])
    if stage == "gen":
        from annotagent.linking.llm import Generator, run_gen

        gen = Generator(model, config.get("max_model_len", 4096), config.get("gpu_memory_utilization", 0.9))
        for corpus in corpora:
            write_tsv(run_gen(_task(corpus), gen), _ldir() / "generated" / f"{corpus}.tsv")
    elif stage == "sapbert":
        from annotagent.linking.sapbert import SapBERT, run as run_sapbert, write_all

        # other name encoders (e.g. BioLORD) reuse this stage under their own method name; only SapBERT
        # feeds gen_sieve and the candidate lists, so a comparison run never overwrites them
        method = config.get("method", "sapbert")
        encoder = SapBERT(model, batch_size=config.get("batch_size", 1024), max_length=config.get("max_length", 25),
                          pooling=config.get("pooling", "cls"))
        for corpus in corpora:
            task = _task(corpus)
            targets = sorted(set(task["target"]))
            gen_path = _ldir() / "generated" / f"{corpus}.tsv"
            gen_names = read_tsv(gen_path) if gen_path.exists() else None
            names = {t: ontology.load(t).names for t in targets}
            t0 = time.time()
            preds = run_sapbert(task, names, encoder, gen_names, method=method)
            logger.info("%s on %s: %.0f s", method, corpus, time.time() - t0)
            if method != "sapbert":
                write_all(preds, _ldir() / "predictions" / corpus)
                continue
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
    elif stage == "gliner":
        run_gliner(config)
    elif stage == "detectors":
        run_detectors(config)
    elif stage == "krissbert":
        run_krissbert(config)
    elif stage == "llm_detect":
        from annotagent.linking.llm_detect import run as run_llm_detect

        run_llm_detect(config)
    else:
        raise ValueError(f"Unknown stage {stage!r}")


def _device() -> str:
    try:
        import torch
    except ImportError:  # CPU-only detector environments (scispaCy, AIONER collect)
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_gliner(config: dict) -> None:
    """GLiNER detections for every (model, wording, corpus) -> `detections/<corpus>/<model>__<wording>.tsv`.

    Texts come from `linking/texts/<corpus>/<paper_id>.txt` (written by `annotagent link-texts`).

    Args:
        config: stage config with models, wordings, corpora and optional threshold, batch_size, max_words.
    """
    from annotagent.linking import gliner

    device = _device()
    for name in config["models"]:
        model = gliner.load_model(name, device)
        for corpus in config.get("corpora", ["craft", "gp2_full"]):
            tdir = _ldir() / "texts" / corpus
            texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted(tdir.glob("*.txt"))}
            logger.info("GLiNER %s on %s: %d texts", name, corpus, len(texts))
            for wording in config.get("wordings", list(gliner.WORDINGS)):
                labels = gliner.label_map(wording, gliner.CORPUS_TYPES[corpus])
                t0 = time.time()
                det = gliner.detect(model, texts, labels, config.get("threshold", 0.1),
                                    config.get("batch_size", 16), config.get("max_words", 200))
                _write_detections(corpus, name.split("/")[-1], wording, det, time.time() - t0, texts, device)
        del model


def run_krissbert(config: dict) -> None:
    """KRISSBERT re-ranking of candidate lists -> `predictions/<corpus>/krissbert_{names,names_craft}.tsv`.

    Args:
        config: stage config with model, corpora and optional max_names, craft_cap, max_candidates, batch_size.
    """
    from annotagent.linking import krissbert

    enc = krissbert.Encoder(config.get("model", krissbert.MODEL), _device(), batch_size=config.get("batch_size", 256))
    craft_train = _task("craft")
    craft_train = craft_train[craft_train["stratum"] == "train"]
    craft_protos = krissbert.task_prototypes(craft_train, config.get("craft_cap", 20))
    craft_vecs = enc.encode(craft_protos)
    k = config.get("max_candidates", 20)
    for corpus in config.get("corpora", ["craft", "gp2_full"]):
        task = _task(corpus)
        cands = read_tsv(_ldir() / "candidates" / f"{corpus}.tsv")
        cands = cands[cands["rank"].astype(int) <= k]
        curies = set(cands["curie"])
        names = pd.concat([ontology.load(t).names for t in sorted(set(task["target"]))], ignore_index=True)
        name_protos = krissbert.name_prototypes(curies, names, config.get("max_names", 8))
        name_vecs = enc.encode(name_protos)
        ment = task[["mention_id", "span_text", "context"]].copy()
        lr = [krissbert.split_context(s, c) for s, c in zip(ment["span_text"], ment["context"])]
        ment["left"], ment["right"], ment["mention"] = [x for x, _ in lr], [y for _, y in lr], ment["span_text"]
        uniq = ment.drop_duplicates(["left", "mention", "right"])
        uvecs = enc.encode(uniq)
        key = {k3: v for k3, v in zip(zip(uniq["left"], uniq["mention"], uniq["right"]), uvecs)}
        mvecs = {m: key[(a, b, c)] for m, a, b, c in zip(ment["mention_id"], ment["left"], ment["mention"], ment["right"])}
        logger.info("KRISSBERT %s: %d mentions (%d unique), %d name prototypes for %d concepts",
                    corpus, len(ment), len(uniq), len(name_protos), len(curies))
        out = _ldir() / "predictions" / corpus
        write_tsv(krissbert.rerank(task, cands, mvecs, name_protos["curie"].tolist(), name_vecs,
                                   "krissbert_names", k), out / "krissbert_names.tsv")
        keep = craft_protos["curie"].isin(curies).to_numpy()
        both_curies = name_protos["curie"].tolist() + craft_protos.loc[keep, "curie"].tolist()
        both_vecs = np.concatenate([name_vecs, craft_vecs[keep]])
        write_tsv(krissbert.rerank(task, cands, mvecs, both_curies, both_vecs, "krissbert_names_craft", k),
                  out / "krissbert_names_craft.tsv")


def _write_detections(corpus: str, model: str, config_name: str, det: pd.DataFrame, seconds: float,
                      texts: dict[str, str], device: str) -> None:
    """Write `detections/<corpus>/<model>__<config>.tsv` and a `.meta.json` sidecar with runtime (for throughput)."""
    out = _ldir() / "detections" / corpus / f"{model}__{config_name}.tsv"
    write_tsv(det, out)
    meta = {"model": model, "config": config_name, "seconds": round(seconds, 1), "n_papers": len(texts),
            "n_chars": sum(map(len, texts.values())), "device": device, "n_spans": len(det)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def run_detectors(config: dict) -> None:
    """Run non-GLiNER detectors (`linking/detectors.py`) -> `detections/<corpus>/<model>__<config>.tsv`.

    Args:
        config: stage config with corpora and a `detectors` list of {name, ...options}; names: hunflair2, openbioner, scispacy, aioner
            (step prep: write PubTator input; step collect: read AIONER output).
    """
    from annotagent.eval.detect import SCORE_TYPES
    from annotagent.linking import detectors

    device = _device()
    for corpus in config.get("corpora", ["craft", "gp2_full"]):
        tdir = _ldir() / "texts" / corpus
        texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted(tdir.glob("*.txt"))}
        types = SCORE_TYPES[corpus]
        for det in config["detectors"]:
            name = det["name"]
            if name == "hunflair2":
                t0 = time.time()
                out = detectors.run_hunflair2(texts, types, det.get("batch_size", 32), det.get("max_words", 200))
                _write_detections(corpus, "hunflair2", "default", out, time.time() - t0, texts, device)
            elif name == "openbioner":
                model = det.get("model", "disi-unibo-nlp/openbioner-base-v2")
                for variant in det.get("descriptions", list(detectors.DESCRIPTIONS)):
                    t0 = time.time()
                    out = detectors.run_openbioner(texts, types, detectors.DESCRIPTIONS[variant], model, device,
                                                   det.get("batch_size", 16), det.get("max_words", 200))
                    _write_detections(corpus, model.split("/")[-1], variant, out, time.time() - t0, texts, device)
            elif name == "scispacy":
                for m in det.get("models", list(detectors.SCISPACY_TYPES)):
                    t0 = time.time()
                    out = detectors.run_scispacy(texts, types, m, det.get("batch_size", 32), det.get("max_words", 200))
                    _write_detections(corpus, f"scispacy-{m}", "default", out, time.time() - t0, texts, device)
            elif name == "aioner" and det.get("step") == "prep":
                detectors.write_aioner_input(texts, _ldir() / "aioner" / "input" / corpus / f"{corpus}.txt",
                                             det.get("max_words", 200))
            elif name == "aioner" and det.get("step") == "collect":
                for mdir in sorted((_ldir() / "aioner" / "output").glob("*")):
                    out_file = mdir / corpus / f"{corpus}.txt"
                    if not out_file.exists():
                        logger.warning("AIONER %s: no output for %s", mdir.name, corpus)
                        continue
                    secs = mdir / corpus / "seconds.txt"
                    seconds = float(secs.read_text()) if secs.exists() else float("nan")
                    out = detectors.read_aioner_output(out_file, texts, types)
                    _write_detections(corpus, f"aioner-{mdir.name}", "default", out, seconds, texts, "cpu")
            elif name == "vaner2" and det.get("step") == "prep":
                detectors.write_aioner_input(texts, _ldir() / "vaner2" / "data" / "annotagent" / "test" /
                                             f"{corpus}.pubtator", det.get("max_words", 200))
            elif name == "vaner2" and det.get("step") == "collect":
                pred = _ldir() / "vaner2" / "results" / "annotagent" / "VANER2" / "predictions" / f"{corpus}.pubtator"
                if not pred.exists():
                    logger.warning("VANER2: no output for %s", corpus)
                    continue
                # one VANER2 run tags every corpus: apportion its time by characters
                secs = pred.parent / "seconds.txt"
                total = sum(len(p.read_text(encoding="utf-8")) for c in config.get("corpora", ["craft", "gp2_full"])
                            for p in (_ldir() / "texts" / c).glob("*.txt"))
                share = sum(map(len, texts.values())) / total if total else 1.0
                seconds = float(secs.read_text()) * share if secs.exists() else float("nan")
                _write_detections(corpus, "vaner2", "default", detectors.read_vaner2_output(pred, texts, types),
                                  seconds, texts, "cuda")
            else:
                raise ValueError(f"Unknown detector {name!r}")
