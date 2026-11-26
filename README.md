# annotagent

Context-aware annotation of biomedical literature. annotagent will run a set of
specialised seq2struct extractors (one per entity type), then reconcile and
normalize their outputs. It starts as a fix for a concrete failure in the
[CARD Catalog](https://alzheimersdatahub.org): Europe PMC SciLite tags **GP2**
(the Global Parkinson's Genetics Program) as a gene/protein and links it to an
unrelated viral fusion protein (UniProt Q66810, "GP2-delta").

Rule-based taggers (SciLite, PubTator3) do not resolve ambiguous mentions in
context, particularly dataset/cohort/program acronyms that collide with gene
symbols.

**Origin.** annotagent grew out of
[nih-card/card_catalog_v0#11](https://github.com/nih-card/card_catalog_v0/issues/11)
("Add PubTator3 annotation layer"), which proposed PubTator3 next to SciLite for
normalized gene/variant identifiers. The GP2 mislinking surfaced while comparing the two.

## Architecture (target)

1. **Specialists**: one seq2struct model per entity type (gene_protein, variant,
   resource, cell_model, method), section text in, structured spans out.
2. **Orchestrator**: a deterministic DAG over paper sections (not a learned router).
3. **Adjudication**: resolves cross-type conflicts using in-document abbreviation
   definitions and a known-resource acronym list.
4. **Normalization / ontology linking**: maps entities to identifiers (NCBI Gene/HGNC,
   dbSNP, Cellosaurus, MeSH, plus a resource registry).
   [SchemaLink](https://github.com/BioDataUniMI/schemalink-api) (UniMi BioData)
   is the main reference design, both for schema-driven extraction (LinkML classes with
   per-class ontology `annotators`) and for ontology grounding (OAK / bbop-sqlite
   ontologies, in [schemalink-engine](https://github.com/BioDataUniMI/schemalink-engine)).
   Evaluation so far (code reading, 2026-11-17):
   - its grounding is context-free: the mention string alone is matched exactly
     against labels and synonyms, then fuzzy-matched; unmatched mentions are dropped.
     On its own it would not fix GP2;
   - it has no NCBI Gene, dbSNP or Cellosaurus out of the box, and no offsets or
     confidence in its outputs; the LLM backend is OpenAI-only;
   - licenses: engine MIT (reusable with attribution); API and webapp AGPL-3.0
     (call as a service only, never copy into this repo).

   Plan: reuse the OAK candidate-generation approach and the per-class `annotators`
   config pattern, and add annotagent's context-aware choice step on top
   (sentence + candidate definitions + type constraints). Then benchmark exact
   SchemaLink-style grounding, grounding plus context, and SciLite/PubTator IDs
   on the labelled GP2 mentions before depending on any of them.

## Status: Phase 1 — evaluation harness

Before building models we need numbers, not anecdotes. Phase 1 provides:

| Piece | Module |
|---|---|
| Output contract (Pydantic + JSON schema) | `annotagent.schema`, `schemas/annotation.schema.json` |
| SciLite → contract (CARD Catalog table) | `annotagent.adapters.scilite` |
| PubTator3 → contract (BioC JSON, cached, rate-limited) | `annotagent.adapters.pubtator` |
| Schwartz–Hearst + baseline adjudicator | `annotagent.rules.abbreviations` |
| Corpus manifest from catalog `misc_publications` | `annotagent.corpus` |
| Labelling-sheet sampler (stratified by ambiguity) | `annotagent.eval.sampler` |
| Scoring per source / stratum | `annotagent.eval.score` |
| Resource-acronym × HGNC collision audit | `annotagent.audit.acronym_collisions` |

Not built yet: specialists, training, orchestrator (`annotagent/specialists/`
and `annotagent/orchestrator.py` are placeholders).

## Install

```bash
uv venv && uv pip install -e ".[dev]"     # base: pandas, pydantic, requests
uv pip install -e ".[train]"              # later: torch, transformers, peft, datasets
cp .env.template .env                      # set CARD_CATALOG_DIR
```

## Sandbox corpus: GP2

The Phase 1 sandbox is every paper the catalog links to GP2 (from
`tables/final/misc_publications_*.tsv`), with **all** SciLite annotation types.

```bash
annotagent corpus --resource GP2          # data/corpus/gp2/manifest.tsv
annotagent scilite                        # data/corpus/gp2/scilite.tsv (+ rejected_scilite.tsv)
annotagent pubtator                       # data/corpus/gp2/pubtator3.tsv
annotagent adjudicate --with-text         # adjudicated_scilite.tsv, suppressed_scilite.tsv
annotagent sample                         # labelling_sheet_scilite.tsv (all gene/protein mentions)
# ... label the sheet ...
annotagent score --sheet data/corpus/gp2/labelling_sheet_scilite.tsv \
    --compare pubtator3 adjudicated_scilite
annotagent audit-collisions               # data/audit/acronym_collisions.tsv
```

`--catalog-dir PATH` is a global option and goes before the subcommand.

### Labelling

Each sheet row is one (paper, span, candidate id). By default repeated mentions
within a paper are collapsed ("one sense per discourse"); `n_occurrences` says
how many raw annotations the row covers. Fill `label` with one of:

| label | meaning |
|---|---|
| `correct` | the span is the proposed type and the candidate id is right |
| `wrong_type` | the span is an entity, but not this type (e.g. GP2 the program) |
| `wrong_id` | right type, wrong identifier |
| `not_entity` | not a named entity |

Strata: `resource_collision` (span is a catalog resource acronym),
`hgnc_ambiguous` (HGNC string for >1 gene), `hgnc_unambiguous` (control),
`no_hgnc_match` (e.g. full protein names).

### Recall gold (blind annotation)

The reviewed tool annotations (`data/review/gp2/annotation_review.tsv`) only judge spans the
tools proposed. To measure what they miss, Claude agents annotate every full text from
scratch without seeing tool output, and a second agent verifies every entity the tools did
not produce (`annotagent/eval/blind.py`; agent prompts in `workflows/`, run with the Claude
Code Workflow tool). Results: `reports/gp2_ner_recall.md`.

```bash
annotagent blind-prep                     # data/review/gp2/blind/chunks/, workitems.json
# run workflows/gp2-blind-annotation.js   -> blind/annotations/<paper>.part<k>.json
annotagent blind-candidates               # blind_annotations.tsv, candidates.tsv, verify_items/
# run workflows/gp2-blind-verify.js       -> blind/verify/<paper>.part<k>.json
annotagent blind-score                    # gold_recall.tsv, recall_summary.tsv, tool_misses_top.tsv
annotagent link-task                      # also builds the gp2_full linking task from gold_recall.tsv
```

## Gold corpus: CRAFT

[CRAFT](https://github.com/UCDenver-ccp/CRAFT) (CC BY 3.0) is 97 full-text PMC
articles (mouse genomics) with expert annotations, with offsets, from OBO ontologies:
CHEBI, CL, GO (BP/CC/MF), MONDO, NCBITaxon, PR, SO, UBERON. It is a read-only input
(`--craft-dir` / `CRAFT_DIR`, default `data/cache/craft`); only the core annotation
set of each ontology is read, not the `+extensions` variants.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/UCDenver-ccp/CRAFT.git data/cache/craft
git -C data/cache/craft sparse-checkout set --no-cone 'articles/txt/*' 'articles/ids/*' \
  'concept-annotation/CHEBI/CHEBI/*' 'concept-annotation/CL/CL/*' 'concept-annotation/GO/GO_BP/GO_BP/*' \
  'concept-annotation/GO/GO_CC/GO_CC/*' 'concept-annotation/GO/GO_MF/GO_MF/*' \
  'concept-annotation/MONDO/MONDO_without_genotype_annotations/*' 'concept-annotation/NCBITaxon/NCBITaxon/*' \
  'concept-annotation/PR/PR/*' 'concept-annotation/SO/SO/*' 'concept-annotation/UBERON/UBERON/*'

annotagent craft                      # data/corpus/craft/manifest.tsv, gold.tsv (+ rejected_gold.tsv)
annotagent europepmc --corpus craft   # scilite.tsv, from the Europe PMC Annotations API
annotagent pubtator --corpus craft    # pubtator3.tsv
annotagent score-gold --corpus craft  # scores/gold_scores.tsv, scores/unaligned_<source>.tsv
```

`score-gold` places each source's mentions on the CRAFT text by matching span and
surrounding context (SciLite has no offsets; PubTator3 offsets are on its own text),
maps their IDs into each CRAFT ontology (MONDO SSSOM for MeSH/UMLS/OMIM → MONDO;
PR promapping plus MGI/HGNC for UniProt/NCBI Gene → PR), then scores per ontology:
span detection (ID ignored), lenient and strict mention linking, and per-paper
concepts. See `annotagent/eval/gold.py` for definitions. Known caveats: ID matching
is exact, so annotation-policy differences count as errors (CRAFT tags "mice" as
the genus *Mus*, NCBITaxon:10088; PubTator3 uses *Mus musculus*, 10090); PubTator3
chemicals (MeSH) have no route to CHEBI; neither source covers CL, UBERON or SO.

### Encoder models: GLiNER detection, KRISSBERT re-ranking

```bash
annotagent link-texts                      # data/linking/texts/{craft,gp2_full}/ for the GPU job
deploy/k8s/submit.sh encoders --apply      # GLiNER (2 models x 3 label wordings) then KRISSBERT
annotagent detect-score                    # wording + threshold per type chosen on dev, scored on test
annotagent link-score                      # adds krissbert_names / krissbert_names_craft rows
```

GLiNER types are given as label wordings (`linking/gliner.py` `WORDINGS`); the choice per
type is made on the CRAFT dev split and 6 GP2 dev papers only (`eval/detect.py`). KRISSBERT
re-ranks the rerank-stage candidates by similarity to prototypes: ontology names, plus
CRAFT training-split mentions in context (`linking/krissbert.py`); for that variant only
CRAFT dev/test strata are fair.

## Output contract

One row per (paper, span): `paper_id`, `section`, `span_text`, `char_start`,
`char_end`, `entity_type`, `normalized_id`, `ontology`, `confidence`,
`evidence_sentence`, `source`, `source_version`, plus two optional extensions:
`source_entity_type` (the source's raw type) and `normalized_label` (the
source's name for the id). Offsets are relative to the section text and are
empty for SciLite, which reports only prefix/exact/postfix.

## Composition

annotagent and data-gatherer are independent peers; neither imports the other.
The CARD Catalog imports both and composes them:

```
data-gatherer: fetch · parse · chunk ──► (catalog adapter) ──► Chunk
annotagent:    route(Chunk) → type flags ──► dispatch by flag, configured in the catalog:
                 dataset → data-gatherer's dataset extractor
                 genes, diseases, resources, … → annotagent annotators
               ──► Annotation (contract) ──► adjudication ──► catalog tables
```

The only coupling is the contracts in `annotagent/schema.py`: `Chunk` (input) and
`Annotation` (output), with JSON schemas in `schemas/`. Adapters between
data-gatherer's chunk dicts and `Chunk` live in the catalog. annotagent reads
catalog tables only as read-only files.

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md): free for noncommercial use, including
research, education, and use by nonprofits and government institutions.
Commercial use requires a separate license from DataTecnica.
