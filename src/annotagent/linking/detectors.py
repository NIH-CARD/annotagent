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


# scispaCy NER models: their labels -> our types ("go" = GO, any aspect)
SCISPACY_TYPES: dict[str, dict[str, str]] = {
    "en_ner_bc5cdr_md": {"CHEMICAL": "chemical", "DISEASE": "disease"},
    "en_ner_bionlp13cg_md": {
        "GENE_OR_GENE_PRODUCT": "gene_protein", "SIMPLE_CHEMICAL": "chemical", "AMINO_ACID": "chemical",
        "CANCER": "disease", "PATHOLOGICAL_FORMATION": "disease", "CELL": "cell_type",
        "CELLULAR_COMPONENT": "cellular_component", "ORGANISM": "organism", "ANATOMICAL_SYSTEM": "anatomy",
        "DEVELOPING_ANATOMICAL_STRUCTURE": "anatomy", "IMMATERIAL_ANATOMICAL_ENTITY": "anatomy",
        "MULTI-TISSUE_STRUCTURE": "anatomy", "ORGAN": "anatomy", "ORGANISM_SUBDIVISION": "anatomy",
        "ORGANISM_SUBSTANCE": "anatomy", "TISSUE": "anatomy"},
    "en_ner_jnlpba_md": {"PROTEIN": "gene_protein", "DNA": "gene_protein", "RNA": "gene_protein",
                         "CELL_TYPE": "cell_type", "CELL_LINE": "cell_model"},
    "en_ner_craft_md": {"GGP": "gene_protein", "SO": "sequence_feature", "TAXON": "organism", "CHEBI": "chemical",
                        "GO": "go", "CL": "cell_type"},
}

# AIONER labels -> our types
AIONER_TYPES = {"Gene": "gene_protein", "Chemical": "chemical", "Disease": "disease", "Species": "organism",
                "Variant": "variant", "CellLine": "cell_model"}


def run_scispacy(texts: dict[str, str], types: list[str], model_name: str, batch_size: int = 32,
                 max_words: int = 200) -> pd.DataFrame:
    """Tag texts with a scispaCy NER model, keeping spans of the requested types (and GO).

    Args:
        texts: {paper_id: full text}.
        types: Our entity types to keep ("go" is always kept for models that tag GO).
        model_name: Installed scispaCy model package (a `SCISPACY_TYPES` key).
        batch_size: Passages per spaCy pipe batch.
        max_words: Passage size.

    Returns:
        Detections (`DETECTION_COLUMNS`), document offsets; score is 1 (scispaCy gives none).
    """
    import spacy

    mapping = SCISPACY_TYPES[model_name]
    nlp = spacy.load(model_name)
    items = _passages(texts, max_words)
    rows = []
    for (p, off, _), doc in zip(items, nlp.pipe([c for _, _, c in items], batch_size=batch_size)):
        for e in doc.ents:
            ours = mapping.get(e.label_)
            if ours and (ours in types or ours == "go"):
                rows.append({"paper_id": p, "char_start": off + e.start_char, "char_end": off + e.end_char,
                             "span_text": e.text, "label": e.label_, "entity_type": ours, "score": 1.0})
    logger.info("scispaCy %s: %d passages, %d spans", model_name, len(items), len(rows))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def write_aioner_input(texts: dict[str, str], path, max_words: int = 200) -> int:
    """Write texts as AIONER PubTator input: one sub-document `<paper>__<offset>` per passage, empty title.

    Whitespace is mapped to spaces (same length), so passage offsets stay valid.

    Args:
        texts: {paper_id: full text}.
        path: Output file (pathlib.Path).
        max_words: Passage size.

    Returns:
        Number of sub-documents written.
    """
    docs = [f"{p}__{off}|t|\n{p}__{off}|a|{re.sub(r'\s', ' ', c)}" for p, off, c in _passages(texts, max_words)
            if c.strip()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(docs) + "\n", encoding="utf-8")
    logger.info("AIONER input: %d sub-documents -> %s", len(docs), path)
    return len(docs)


def read_aioner_output(path, texts: dict[str, str], types: list[str]) -> pd.DataFrame:
    """Read AIONER PubTator output back into detections with document offsets.

    AIONER tags `title + " " + abstract`; the title is empty, so its offsets are one past the passage's.

    Args:
        path: AIONER output file (pathlib.Path).
        texts: {paper_id: full text}, to restore span text.
        types: Our entity types to keep.

    Returns:
        Detections (`DETECTION_COLUMNS`); score is 1 (AIONER gives none).
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) != 5:
            continue
        doc, start, end, _, label = f
        paper, off = doc.rsplit("__", 1)
        ours = AIONER_TYPES.get(label)
        if ours in types and paper in texts:
            s, e = int(off) + int(start) - 1, int(off) + int(end) - 1
            rows.append({"paper_id": paper, "char_start": s, "char_end": e, "span_text": texts[paper][s:e],
                         "label": label, "entity_type": ours, "score": 1.0})
    logger.info("AIONER output %s: %d spans", path, len(rows))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def vaner2_map(label: str) -> str | None:
    """Map a VANER2 type-head name to our type (None if unmapped)."""
    t = label.lower().replace("_", "").replace(" ", "")
    for keys, ours in [(("cellline",), "cell_model"), (("celltype", "cell"), "cell_type"),
                       (("gene", "protein"), "gene_protein"), (("chemical", "drug"), "chemical"),
                       (("disease",), "disease"), (("species", "organism", "taxon"), "organism"),
                       (("variant", "mutation", "dnamutation", "proteinmutation", "snp"), "variant"),
                       (("anatomy", "anatomical"), "anatomy")]:
        if any(t.startswith(k) for k in keys):
            return ours
    return None


def _number(value: str) -> str:
    """VANER2 writes scores as `tensor(0.7422)`: keep the number."""
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value)
    return m.group(0) if m else "nan"


def read_vaner2_output(path, texts: dict[str, str], types: list[str]) -> pd.DataFrame:
    """Read VANER2 PubTator predictions (`doc, start, end, mention, type, linking, score`) into detections.

    Input was written by `write_aioner_input` (empty title); VANER2 tags `"\\n" + passage`, so offsets are one past
    the passage's.

    Args:
        path: VANER2 `predictions/<corpus>.pubtator` file (pathlib.Path).
        texts: {paper_id: full text}, to restore span text.
        types: Our entity types to keep.

    Returns:
        Detections (`DETECTION_COLUMNS`), with VANER2's score.
    """
    rows, unmapped = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) != 7:
            continue
        doc, start, end, _, label, _, score = f
        paper, off = doc.rsplit("__", 1)
        ours = vaner2_map(label)
        if ours is None:
            unmapped.add(label)
        if ours in types and paper in texts:
            s, e = int(off) + int(start) - 1, int(off) + int(end) - 1
            rows.append({"paper_id": paper, "char_start": s, "char_end": e, "span_text": texts[paper][s:e],
                         "label": label, "entity_type": ours, "score": round(float(_number(score)), 4)})
    if unmapped:
        logger.info("VANER2: unmapped types %s", sorted(unmapped))
    logger.info("VANER2 output %s: %d spans", path, len(rows))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def spans_from_strings(text: str, paper: str, entities: list[dict], types: list[str]) -> list[dict]:
    """Turn an LLM's list of (mention string, type) into spans: every occurrence of the string in the text.

    An occurrence counts only at word boundaries (no letter or digit right before or after it), matched exactly
    (same characters and case), so the LLM is scored like the span detectors.

    Args:
        text: The paper's full text.
        paper: Paper id.
        entities: [{"text": mention, "type": our type}] as returned by the LLM.
        types: Our entity types to keep.

    Returns:
        Detection rows (`DETECTION_COLUMNS`), score 1.
    """
    rows, seen = [], set()
    for e in entities:
        mention, typ = str(e.get("text", "")).strip(), e.get("type")
        if not mention or typ not in types or (mention, typ) in seen:
            continue
        seen.add((mention, typ))
        for m in re.finditer(r"(?<![0-9A-Za-z])" + re.escape(mention) + r"(?![0-9A-Za-z])", text):
            rows.append({"paper_id": paper, "char_start": m.start(), "char_end": m.end(), "span_text": mention,
                         "label": typ, "entity_type": typ, "score": 1.0})
    return rows
