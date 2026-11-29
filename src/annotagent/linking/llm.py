"""Open-weights LLM linkers run with vLLM offline batch inference (GPU; vLLM image).

Two methods, both zero-shot and greedy (temperature 0), with JSON-constrained output:

llm_gen (generate, then ground): the model reads the mention in context and writes
  the standard term name in the target ontology, expanding abbreviations. The name
  is grounded afterwards (`gen_sieve` by dictionary, `gen_sapbert` by SapBERT).

llm_rerank: the model picks one of the candidate terms (union of SapBERT, sieve and
  generated-name candidates, with labels, synonyms and definitions) or "none". The
  chosen term ranks first; the other candidates follow in their original order
  (if "none", the original order is kept and `pass` is `none`).

Prompts are deduplicated on (target, span, context[, candidates]). vLLM is imported
inside functions only.
"""

import json
import logging
import re

import pandas as pd

from annotagent.linking.lexical import PREDICTION_COLUMNS

logger = logging.getLogger(__name__)

SYSTEM = "You are an expert biomedical curator who maps text mentions to ontology terms."
TARGET_DESCRIPTIONS = {
    "HGNC": "HGNC, the human gene nomenclature. Give the official HGNC gene symbol",
    "PR": "the Protein Ontology (PR). Give the protein or gene product name",
    "MONDO": "MONDO, the disease ontology. Give the disease name",
    "CHEBI": "ChEBI, chemical entities of biological interest. Give the chemical entity name",
    "GO": "the Gene Ontology. Give the GO term name (biological process, cellular component or molecular function)",
    "NCBITaxon": "the NCBI Taxonomy. Give the scientific name of the taxon",
    "CL": "the Cell Ontology. Give the cell type name",
    "UBERON": "UBERON, the anatomy ontology. Give the anatomical structure name",
    "SO": "the Sequence Ontology. Give the sequence feature name",
}
GEN_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}


def gen_prompt(span: str, context: str, target: str) -> list[dict]:
    """Chat messages asking for the standard term name of a mention."""
    user = (f"Text: {context}\n\nMention: \"{span}\"\n\n"
            f"Target ontology: {TARGET_DESCRIPTIONS.get(target, target)}.\n"
            "Using the text, expand abbreviations and resolve what the mention refers to. "
            "Answer with the standard term name only, as JSON: {\"name\": \"...\"}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def rerank_prompt(span: str, context: str, target: str, candidates: list[dict]) -> list[dict]:
    """Chat messages asking the model to choose among numbered candidates (0 = none)."""
    lines = []
    for i, c in enumerate(candidates, 1):
        syn = f"; synonyms: {', '.join(c['synonyms'][:4])}" if c["synonyms"] else ""
        definition = f"; definition: {c['definition'][:160]}" if c["definition"] else ""
        lines.append(f"{i}. {c['label']} [{c['curie']}]{syn}{definition}")
    user = (f"Text: {context}\n\nMention: \"{span}\"\n\nTarget ontology: {TARGET_DESCRIPTIONS.get(target, target)}.\n\n"
            "Candidate terms:\n" + "\n".join(lines) + "\n0. none of these\n\n"
            "Which candidate does the mention refer to in this text? Answer as JSON: {\"choice\": <number>}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_json_field(text: str, key: str):
    """Read `key` from a JSON answer; fall back to a regex if the JSON is malformed."""
    try:
        return json.loads(text)[key]
    except (json.JSONDecodeError, KeyError, TypeError):
        m = re.search(rf'"{key}"\s*:\s*"?([^"}}]*)"?', text)
        return m.group(1).strip() if m else None


class Generator:
    """vLLM offline engine with JSON-constrained greedy decoding."""

    def __init__(self, model: str, max_model_len: int = 4096, gpu_memory_utilization: float = 0.9,
                 **engine_args):
        """Load the model.

        Args:
            model: Hugging Face model id.
            max_model_len: Context length.
            gpu_memory_utilization: Share of GPU memory for vLLM.
            **engine_args: Further vLLM engine arguments (e.g. structured_outputs_config).
        """
        from vllm import LLM

        if isinstance(engine_args.get("structured_outputs_config"), dict):
            from vllm.config import StructuredOutputsConfig

            engine_args["structured_outputs_config"] = StructuredOutputsConfig(**engine_args["structured_outputs_config"])
        self.llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       enable_prefix_caching=True, **engine_args)

    def chat(self, conversations: list[list[dict]], schema: dict | list[dict], max_tokens: int = 64,
             **sampling) -> list[str]:
        """Generate one JSON answer per conversation (greedy unless `sampling` overrides it).

        Args:
            conversations: Chat messages per prompt.
            schema: One JSON schema for all prompts, or one per prompt.
            max_tokens: Output token limit.
            **sampling: SamplingParams overrides (temperature, top_p, top_k, presence_penalty, seed, ...).
        """
        from vllm import SamplingParams

        schemas = schema if isinstance(schema, list) else [schema] * len(conversations)
        opts = {"temperature": 0, **sampling}
        try:
            from vllm.sampling_params import StructuredOutputsParams
            params = [SamplingParams(max_tokens=max_tokens, structured_outputs=StructuredOutputsParams(json=s), **opts)
                      for s in schemas]
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            params = [SamplingParams(max_tokens=max_tokens, guided_decoding=GuidedDecodingParams(json=s), **opts)
                      for s in schemas]
        outputs = self.llm.chat(conversations, params, use_tqdm=True)
        return [o.outputs[0].text for o in outputs]


def run_gen(task: pd.DataFrame, gen: Generator) -> pd.DataFrame:
    """Generate a standard term name per mention.

    Args:
        task: Linking task table.
        gen: Loaded generator.

    Returns:
        Table mention_id, gen_name.
    """
    keys = list(zip(task["target"], task["span_text"], task["context"]))
    uniq = sorted(set(keys))
    logger.info("llm_gen: %d mentions, %d distinct prompts", len(task), len(uniq))
    answers = gen.chat([gen_prompt(s, c, t) for t, s, c in uniq], GEN_SCHEMA)
    names = {k: (parse_json_field(a, "name") or "").strip() for k, a in zip(uniq, answers)}
    out = pd.DataFrame({"mention_id": task["mention_id"], "gen_name": [names[k] for k in keys]})
    logger.info("llm_gen: %d empty answers", (out["gen_name"] == "").sum())
    return out


def run_rerank(task: pd.DataFrame, candidates: pd.DataFrame, info: dict[str, dict], gen: Generator,
               max_candidates: int = 20) -> pd.DataFrame:
    """Rerank candidate terms with the LLM.

    Args:
        task: Linking task table.
        candidates: (mention_id, rank, curie) candidate lists.
        info: {curie: {label, synonyms, definition}}.
        gen: Loaded generator.
        max_candidates: Candidates shown per mention.

    Returns:
        Predictions (method `llm_rerank`).
    """
    cands = (candidates.assign(rank=candidates["rank"].astype(int)).sort_values(["mention_id", "rank"])
             .groupby("mention_id")["curie"].apply(lambda s: list(dict.fromkeys(s))[:max_candidates]).to_dict())
    keys, prompts, index = [], [], {}
    for r in task.itertuples(index=False):
        cl = cands.get(r.mention_id, [])
        key = (r.target, r.span_text, r.context, tuple(cl))
        keys.append(key)
        if cl and key not in index:
            index[key] = len(prompts)
            shown = [{"curie": c, **info.get(c, {"label": c, "synonyms": [], "definition": ""})} for c in cl]
            prompts.append(rerank_prompt(r.span_text, r.context, r.target, shown))
    logger.info("llm_rerank: %d mentions, %d distinct prompts", len(task), len(prompts))
    schema = {"type": "object", "properties": {"choice": {"type": "integer", "minimum": 0,
                                                          "maximum": max_candidates}}, "required": ["choice"]}
    answers = gen.chat(prompts, schema, max_tokens=16)
    rows, n_none = [], 0
    for r, key in zip(task.itertuples(index=False), keys):
        cl = list(key[3])
        if not cl:
            continue
        raw = parse_json_field(answers[index[key]], "choice")
        try:
            choice = int(raw)
        except (TypeError, ValueError):
            choice = 0
        if 1 <= choice <= len(cl):
            order, pass_name = [cl[choice - 1]] + [c for c in cl if c != cl[choice - 1]], "chosen"
        else:
            order, pass_name = cl, "none"
            n_none += 1
        rows.extend({"mention_id": r.mention_id, "method": "llm_rerank", "rank": i + 1, "curie": c,
                     "score": 1.0 if (i == 0 and pass_name == "chosen") else 0.0, "pass": pass_name}
                    for i, c in enumerate(order))
    logger.info("llm_rerank: 'none' chosen for %d mentions", n_none)
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
