"""KRISSBERT context-aware re-ranking of linking candidates (GPU stage `krissbert`).

KRISSBERT (microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL, MIT) encodes a mention *in its context*
as `[CLS] left <ENT> mention </ENT> right [SEP]` and links by similarity to *prototypes*: encoded
example mentions of each concept. Here every mention keeps the candidate list built for the
LLM reranker (`linking/stages.build_candidates`), and each candidate is scored by its best
prototype similarity (cosine). Prototype sources:
  names   the concept's label and synonyms as context-free mentions (zero-shot)
  craft   CRAFT training-split mentions with their sentence (supervised examples)
Variant `names_craft` uses both; on CRAFT only the dev/test strata are fair for it.

torch/transformers are imported only inside `Encoder`.
"""

import logging
import random

import numpy as np
import pandas as pd

from annotagent.linking.lexical import PREDICTION_COLUMNS

logger = logging.getLogger(__name__)

MODEL = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
_SCOPE_ORDER = {"label": 0, "symbol": 0, "exact": 1, "related": 2, "narrow": 3, "broad": 4}


def split_context(span: str, context: str) -> tuple[str, str]:
    """Return (left, right) context around the first occurrence of `span` in `context`.

    Args:
        span: Mention text.
        context: Sentence containing it (case-insensitive match as fallback).

    Returns:
        (left, right); ("", "") if the span is not found.
    """
    i = context.find(span)
    if i < 0:
        i = context.lower().find(span.lower())
    if i < 0:
        return "", ""
    return context[:i], context[i + len(span):]


def name_prototypes(curies: set[str], names: pd.DataFrame, max_names: int = 8) -> pd.DataFrame:
    """Context-free prototypes: up to `max_names` names per concept, label and exact synonyms first.

    Args:
        curies: Concepts that need prototypes.
        names: Ontology name table (curie, name, scope).
        max_names: Cap per concept.

    Returns:
        Prototypes (curie, left, mention, right).
    """
    n = names[names["curie"].isin(curies)].copy()
    n["order"] = n["scope"].map(_SCOPE_ORDER).fillna(5)
    n = n.sort_values(["curie", "order"]).drop_duplicates(["curie", "name"])
    n = n.groupby("curie", sort=False).head(max_names)
    return pd.DataFrame({"curie": n["curie"], "left": "", "mention": n["name"], "right": ""})


def task_prototypes(task: pd.DataFrame, cap: int = 20, seed: int = 13) -> pd.DataFrame:
    """Contextual prototypes from gold mentions (e.g. the CRAFT training split), at most `cap` per concept.

    Args:
        task: Linking task rows (span_text, context, gold_ids).
        cap: Maximum examples per concept.
        seed: Sampling seed.

    Returns:
        Prototypes (curie, left, mention, right).
    """
    rows = []
    for r in task.itertuples(index=False):
        left, right = split_context(r.span_text, r.context)
        rows += [(c, left, r.span_text, right) for c in r.gold_ids.split(";") if c]
    df = pd.DataFrame(rows, columns=["curie", "left", "mention", "right"]).drop_duplicates()
    rng = random.Random(seed)
    keep = []
    for _, g in df.groupby("curie", sort=True):
        idx = list(g.index)
        keep += idx if len(idx) <= cap else rng.sample(idx, cap)
    return df.loc[sorted(keep)].reset_index(drop=True)


class Encoder:
    """KRISSBERT mention encoder ([CLS] vector, L2-normalized)."""

    def __init__(self, name: str = MODEL, device: str = "cuda", max_length: int = 64, batch_size: int = 256):
        """Load the model.

        Args:
            name: Hugging Face model id.
            device: torch device.
            max_length: Tokens per mention including markers (the reference code uses 64).
            batch_size: Mentions per forward batch.
        """
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device, self.max_length, self.batch_size = device, max_length, batch_size
        self.ent = self.tok.convert_tokens_to_ids(["<ENT>", "</ENT>"])

    def _ids(self, left: str, mention: str, right: str) -> list[int]:
        """Token ids with the context split evenly around the marked mention (as in the reference code)."""
        enc = lambda s: self.tok.encode(s, add_special_tokens=False) if s else []  # noqa: E731
        m = [self.ent[0], *enc(mention)[: self.max_length - 4], self.ent[1]]
        l_ids, r_ids = enc(left), enc(right)
        room = self.max_length - len(m) - 2
        nl = min(len(l_ids), max(room // 2, room - len(r_ids)))
        nr = min(len(r_ids), room - nl)
        return [self.tok.cls_token_id, *l_ids[len(l_ids) - nl:], *m, *r_ids[:nr], self.tok.sep_token_id]

    def encode(self, protos: pd.DataFrame) -> np.ndarray:
        """Encode rows with columns left, mention, right.

        Args:
            protos: Mentions or prototypes.

        Returns:
            Array (n, hidden) of unit vectors.
        """
        torch = self.torch
        out = []
        rows = list(zip(protos["left"], protos["mention"], protos["right"]))
        for i in range(0, len(rows), self.batch_size):
            ids = [self._ids(*r) for r in rows[i:i + self.batch_size]]
            width = max(map(len, ids))
            pad = self.tok.pad_token_id
            x = torch.tensor([s + [pad] * (width - len(s)) for s in ids], device=self.device)
            with torch.inference_mode():
                h = self.model(input_ids=x, attention_mask=(x != pad).long()).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h.float(), dim=1).cpu().numpy())
            if (i // self.batch_size) % 200 == 0:
                logger.info("KRISSBERT: encoded %d/%d", min(i + self.batch_size, len(rows)), len(rows))
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), dtype=np.float32)


def rerank(task: pd.DataFrame, cands: pd.DataFrame, mention_vecs: dict[str, np.ndarray],
           proto_curies: list[str], proto_vecs: np.ndarray, method: str, max_candidates: int = 20) -> pd.DataFrame:
    """Order each mention's candidates by best prototype similarity.

    Args:
        task: Linking task (mention_id).
        cands: Candidate lists (mention_id, rank, curie).
        mention_vecs: {mention_id: unit vector}.
        proto_curies: Concept of each prototype row.
        proto_vecs: Prototype unit vectors, aligned with `proto_curies`.
        method: Method name to record.
        max_candidates: Candidates considered per mention (same as the LLM reranker).

    Returns:
        Predictions (`PREDICTION_COLUMNS`); candidates without prototypes rank last.
    """
    by_curie: dict[str, list[int]] = {}
    for i, c in enumerate(proto_curies):
        by_curie.setdefault(c, []).append(i)
    cands = cands.assign(rank=cands["rank"].astype(int)).sort_values(["mention_id", "rank"])
    top = {m: g["curie"].tolist()[:max_candidates] for m, g in cands.groupby("mention_id", sort=False)}
    rows = []
    for mid in task["mention_id"]:
        v = mention_vecs.get(mid)
        if v is None or mid not in top:
            continue
        scored = []
        for c in top[mid]:
            idx = by_curie.get(c)
            scored.append((float((proto_vecs[idx] @ v).max()) if idx else -1.0, c))
        scored.sort(key=lambda x: -x[0])
        rows += [{"mention_id": mid, "method": method, "rank": k + 1, "curie": c, "score": round(s, 4), "pass": ""}
                 for k, (s, c) in enumerate(scored)]
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
