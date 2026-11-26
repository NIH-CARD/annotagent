"""GLiNER zero-shot span detection, evaluated as an external detector (GPU stage `gliner`).

GLiNER labels spans with free-text type labels, so each of our entity types is given as one of
three label *wordings* (`WORDINGS`): A short, B descriptive, C split into sub-labels that all
count as the type. A run predicts with every label of one wording at a low threshold and keeps
the scores; the wording and threshold per type are chosen later on dev data
(`annotagent.eval.detect`). With `flat_ner`, filtering a low-threshold run at a higher threshold
gives the same spans as running at that threshold (decoding is greedy by score).

torch and gliner are imported only inside `load_model`/`detect` (the `[train]`-style heavy stack).
"""

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

CRAFT_TYPES = ["disease", "gene_protein", "chemical", "organism", "cell_type", "anatomy", "sequence_feature",
               "biological_process", "cellular_component", "molecular_function"]
GP2_TYPES = ["disease", "gene_protein", "chemical", "organism", "biological_process", "cellular_component",
             "molecular_function", "variant", "resource", "cell_model"]
CORPUS_TYPES = {"craft": CRAFT_TYPES, "gp2_full": GP2_TYPES}

WORDINGS: dict[str, dict[str, list[str]]] = {
    "A": {
        "disease": ["disease"], "gene_protein": ["gene or protein"], "chemical": ["chemical"],
        "organism": ["organism"], "cell_type": ["cell type"], "anatomy": ["anatomical structure"],
        "sequence_feature": ["sequence feature"], "biological_process": ["biological process"],
        "cellular_component": ["cellular component"], "molecular_function": ["molecular function"],
        "variant": ["genetic variant"], "resource": ["research resource"], "cell_model": ["cell line"],
    },
    "B": {
        "disease": ["disease, disorder or clinical phenotype"], "gene_protein": ["gene or gene product"],
        "chemical": ["chemical compound, drug or metabolite"], "organism": ["species or taxon"],
        "cell_type": ["type of cell"], "anatomy": ["anatomical entity, tissue or organ"],
        "sequence_feature": ["gene part or sequence feature, e.g. exon, promoter, mutation"],
        "biological_process": ["biological process or pathway"],
        "cellular_component": ["subcellular structure or organelle"],
        "molecular_function": ["molecular function or enzyme activity"],
        "variant": ["DNA or protein sequence variant"],
        "resource": ["named dataset, cohort, consortium, program or database"],
        "cell_model": ["named cell line or iPSC line"],
    },
    "C": {
        "disease": ["disease", "syndrome", "symptom"], "gene_protein": ["gene", "protein", "protein complex"],
        "chemical": ["drug", "metabolite", "chemical element", "reagent"],
        "organism": ["species", "strain", "model organism"], "cell_type": ["cell type", "cell population"],
        "anatomy": ["organ", "tissue", "body part"], "sequence_feature": ["exon", "promoter", "mutation", "DNA region"],
        "biological_process": ["process", "pathway", "signaling"],
        "cellular_component": ["organelle", "cellular compartment"],
        "molecular_function": ["enzyme activity", "binding activity"],
        "variant": ["SNP", "mutation", "haplotype"],
        "resource": ["dataset", "cohort", "consortium", "research program", "database", "software"],
        "cell_model": ["cell line", "iPSC line"],
    },
}
DETECTION_COLUMNS = ["paper_id", "char_start", "char_end", "span_text", "label", "entity_type", "score"]
_SENT_END = re.compile(r"(?<=[.!?])\s+|\n+")


def label_map(wording: str, types: list[str]) -> dict[str, str]:
    """Map each GLiNER label of a wording to our entity type, for the given types.

    A label shared by two types (e.g. "mutation" in C for sequence_feature and variant) goes to
    the type listed first in `types`.

    Args:
        wording: Key of `WORDINGS`.
        types: Our entity types to detect (e.g. `CRAFT_TYPES`).

    Returns:
        {label: entity type}.
    """
    out: dict[str, str] = {}
    for t in types:
        for label in WORDINGS[wording][t]:
            out.setdefault(label, t)
    return out


def chunk_text(text: str, max_words: int = 200) -> list[tuple[int, str]]:
    """Split a text into passages of at most about `max_words` words at sentence/line breaks.

    Args:
        text: Full text.
        max_words: Target passage size (GLiNER's context is ~384 tokens).

    Returns:
        [(character offset of the passage in `text`, passage)], covering every sentence once.
    """
    bounds, pos = [], 0
    for m in _SENT_END.finditer(text):
        bounds.append((pos, m.start()))
        pos = m.end()
    bounds.append((pos, len(text)))
    chunks, start, end, words = [], None, None, 0
    for s, e in bounds:
        if not text[s:e].strip():
            continue
        n = len(text[s:e].split())
        if start is not None and words + n > max_words:
            chunks.append((start, text[start:end]))
            start, words = None, 0
        if start is None:
            start = s
        end, words = e, words + n
    if start is not None:
        chunks.append((start, text[start:end]))
    return chunks


def load_model(name: str, device: str):
    """Load a GLiNER checkpoint on `device`."""
    from gliner import GLiNER

    return GLiNER.from_pretrained(name).to(device)


def detect(model, texts: dict[str, str], labels: dict[str, str], threshold: float = 0.1,
           batch_size: int = 16, max_words: int = 200) -> pd.DataFrame:
    """Run GLiNER over full texts and return document-offset detections.

    Args:
        model: Loaded GLiNER model.
        texts: {paper_id: full text}.
        labels: {GLiNER label: our entity type} (`label_map`).
        threshold: Minimum span score kept (select higher thresholds later by filtering).
        batch_size: Passages per forward batch.
        max_words: Passage size for `chunk_text`.

    Returns:
        Detections (`DETECTION_COLUMNS`).
    """
    items = [(p, off, chunk) for p, t in texts.items() for off, chunk in chunk_text(t, max_words)]
    rows = []
    for i in range(0, len(items), 512):
        part = items[i:i + 512]
        preds = model.inference([c for _, _, c in part], list(labels), threshold=threshold,
                                batch_size=batch_size, flat_ner=True)
        for (p, off, _), ents in zip(part, preds):
            rows += [{"paper_id": p, "char_start": off + e["start"], "char_end": off + e["end"],
                      "span_text": e["text"], "label": e["label"], "entity_type": labels[e["label"]],
                      "score": round(float(e["score"]), 4)} for e in ents]
        logger.info("GLiNER: %d/%d passages, %d spans so far", min(i + 512, len(items)), len(items), len(rows))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)
