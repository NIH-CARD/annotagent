"""Detector adapters beyond GLiNER: HunFlair2 and OpenBioNER (GPU stage `detectors`).

Each adapter turns a model's output into the detection table used by `annotagent.eval.detect`
(`gliner.DETECTION_COLUMNS`: paper_id, char_start, char_end, span_text, label, entity_type, score) with
document offsets, so every detector is scored the same way (reports/detection_eval_spec.md). Texts are
split into passages with `gliner.chunk_text`; a passage's offset is added back to each span.

Each detector runs in its own environment (their `transformers` pins differ): `flair` for HunFlair2,
IBM `zshot` + spaCy for OpenBioNER. Imports happen inside the run functions.
"""

import logging
import re

import pandas as pd

from annotagent.linking.gliner import DETECTION_COLUMNS, chunk_text

logger = logging.getLogger(__name__)

# HunFlair2 tags (case-insensitive prefix) -> our types
HUNFLAIR_TYPES = {"gene": "gene_protein", "disease": "disease", "chemical": "chemical", "species": "organism",
                  "cell": "cell_model"}

# OpenBioNER type descriptions: two variants per type, chosen per type on dev (like GLiNER's wordings).
DESCRIPTIONS: dict[str, dict[str, str]] = {
    "short": {
        "gene_protein": "A gene or gene product such as a protein, enzyme or receptor.",
        "disease": "A disease, disorder, syndrome or clinical phenotype.",
        "chemical": "A chemical compound, drug, metabolite or other small molecule.",
        "organism": "A species, strain or other taxon of living organism.",
        "cell_type": "A type of cell, such as neurons, astrocytes or T cells.",
        "anatomy": "An anatomical structure, organ, tissue or body part.",
        "sequence_feature": "A part or feature of a DNA or RNA sequence, such as an exon, promoter or mutation.",
        "biological_process": "A biological process or pathway carried out by cells or organisms.",
        "cellular_component": "A subcellular structure, organelle or protein complex location.",
        "molecular_function": "A molecular function or activity of a gene product, such as kinase activity.",
        "variant": "A DNA or protein sequence variant, such as an rsID or a protein change like G2019S.",
        "cell_model": "A named cell line or induced pluripotent stem cell line.",
    },
    "long": {
        "gene_protein": "Mentions of genes and the proteins they encode, written as gene symbols (LRRK2, SNCA, GBA1), "
                        "full gene or protein names (alpha-synuclein, glucocerebrosidase) or protein families.",
        "disease": "Mentions of human or animal diseases, disorders, syndromes and their clinical features, such as "
                   "Parkinson's disease, early-onset Parkinson's disease, dementia, tremor or dyskinesia.",
        "chemical": "Mentions of chemicals: drugs (levodopa), metabolites (dopamine), elements, ions, small molecules "
                    "and laboratory reagents.",
        "organism": "Mentions of organisms and taxa: species names (Homo sapiens, mice, Drosophila), strains and "
                    "model organisms; not people described as patients or participants.",
        "cell_type": "Mentions of cell types and cell populations, such as dopaminergic neurons, microglia, "
                     "fibroblasts or B cells.",
        "anatomy": "Mentions of anatomical entities: organs, tissues, body regions and structures such as the brain, "
                   "substantia nigra, striatum, liver or blood.",
        "sequence_feature": "Mentions of genomic and transcript features: exons, introns, promoters, alleles, "
                            "mutations, loci, transcripts and other DNA or RNA regions.",
        "biological_process": "Mentions of biological processes and pathways, such as autophagy, apoptosis, "
                              "phosphorylation, mitochondrial transport or immune response.",
        "cellular_component": "Mentions of cellular components: organelles and subcellular locations such as "
                              "mitochondria, lysosomes, synapses, membranes or the nucleus.",
        "molecular_function": "Mentions of molecular functions of gene products, such as kinase activity, "
                              "GTPase activity, binding or enzymatic activity.",
        "variant": "Mentions of specific genetic variants: dbSNP identifiers (rs34637584), HGVS notation "
                   "(c.1226A>G, p.Gly2019Ser), short protein changes (G2019S) and named haplotypes.",
        "cell_model": "Mentions of named cell lines and stem cell lines used in experiments, such as HEK293, "
                      "SH-SY5Y or patient-derived iPSC lines.",
    },
}


def _passages(texts: dict[str, str], max_words: int) -> list[tuple[str, int, str]]:
    return [(p, off, chunk) for p, t in texts.items() for off, chunk in chunk_text(t, max_words)]


def hunflair2_map(tag: str) -> str | None:
    """Map a HunFlair2 tag to our type (None if unmapped)."""
    t = tag.lower()
    return next((ours for prefix, ours in HUNFLAIR_TYPES.items() if t.startswith(prefix)), None)


def run_hunflair2(texts: dict[str, str], types: list[str], batch_size: int = 32, max_words: int = 200,
                  model_name: str = "hunflair2") -> pd.DataFrame:
    """Tag texts with HunFlair2 (flair), keeping spans of the requested types.

    Args:
        texts: {paper_id: full text}.
        types: Our entity types to keep.
        batch_size: Passages per flair mini-batch.
        max_words: Passage size.
        model_name: flair model name.

    Returns:
        Detections (`DETECTION_COLUMNS`), document offsets.
    """
    from flair.data import Sentence
    from flair.nn import Classifier

    tagger = Classifier.load(model_name)
    items = _passages(texts, max_words)
    sentences = [Sentence(chunk) for _, _, chunk in items]
    tagger.predict(sentences, mini_batch_size=batch_size)
    rows = []
    for (p, off, _), s in zip(items, sentences):
        for span in s.get_spans():
            label = span.get_label().value
            ours = hunflair2_map(label)
            if ours in types:
                rows.append({"paper_id": p, "char_start": off + span.start_position, "char_end": off + span.end_position,
                             "span_text": span.text, "label": label, "entity_type": ours,
                             "score": round(float(span.get_label().score), 4)})
    logger.info("HunFlair2: %d passages, %d spans", len(items), len(rows))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def run_openbioner(texts: dict[str, str], types: list[str], descriptions: dict[str, str], model_name: str,
                   device: str, batch_size: int = 16, max_words: int = 60) -> pd.DataFrame:
    """Tag texts with OpenBioNER through IBM zshot, one entity per type described by `descriptions`.

    Args:
        texts: {paper_id: full text}.
        types: Our entity types to detect.
        descriptions: {our type: natural-language description} (a `DESCRIPTIONS` variant).
        model_name: Hugging Face model id (e.g. disi-unibo-nlp/openbioner-base-v2).
        device: "cuda" or "cpu".
        batch_size: Passages per spaCy pipe batch.
        max_words: Passage size. zshot left-truncates a passage to 512 tokens minus the longest description,
            and its offset code can crash on truncated input, so passages are kept short.

    Returns:
        Detections (`DETECTION_COLUMNS`), document offsets; score is zshot's span score when present, else 1.
    """
    import spacy
    from zshot import PipelineConfig
    from zshot.linker import LinkerSMXM
    from zshot.utils.data_models import Entity

    names = {t: t.upper() for t in types}
    entities = [Entity(name=names[t], description=descriptions[t], vocabulary=None) for t in types]
    nlp = spacy.blank("en")
    nlp.add_pipe("zshot", config=PipelineConfig(linker=LinkerSMXM(model_name=model_name), entities=entities,
                                                device=device), last=True)
    back = {v: k for k, v in names.items()}
    # zshot splits words on " " only: map other whitespace to spaces (same length, offsets unchanged)
    items = [(p, off, re.sub(r"\s", " ", c)) for p, off, c in _passages(texts, max_words)]
    docs, failed = [], 0
    for b in range(0, len(items), batch_size):
        batch = [c for _, _, c in items[b:b + batch_size]]
        try:
            docs += list(nlp.pipe(batch, batch_size=batch_size))
        except (KeyError, IndexError):
            for c in batch:  # isolate the passage zshot can't handle
                try:
                    docs.append(nlp(c))
                except (KeyError, IndexError):
                    logger.warning("OpenBioNER: zshot failed on a passage, no spans for it: %r", c[:80])
                    docs.append(None)
                    failed += 1
    rows = []
    for (p, off, chunk), doc in zip(items, docs):
        if doc is None:
            continue
        spans = getattr(doc._, "spans", None) or []
        found = [(s.start, s.end, s.label, getattr(s, "score", None)) for s in spans] or \
                [(e.start_char, e.end_char, e.label_, None) for e in doc.ents]
        for start, end, label, score in found:
            ours = back.get(label)
            if ours:
                rows.append({"paper_id": p, "char_start": off + start, "char_end": off + end,
                             "span_text": chunk[start:end], "label": label, "entity_type": ours,
                             "score": round(float(score), 4) if score is not None else 1.0})
    logger.info("OpenBioNER: %d passages (%d failed), %d spans", len(items), failed, len(rows))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)
