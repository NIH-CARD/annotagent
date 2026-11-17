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

## Output contract

One row per (paper, span): `paper_id`, `section`, `span_text`, `char_start`,
`char_end`, `entity_type`, `normalized_id`, `ontology`, `confidence`,
`evidence_sentence`, `source`, `source_version`, plus two optional extensions:
`source_entity_type` (the source's raw type) and `normalized_label` (the
source's name for the id). Offsets are relative to the section text and are
empty for SciLite, which reports only prefix/exact/postfix.

## Dependency direction

CARD Catalog → data-gatherer → annotagent (as `data-gatherer[annotagent]`).
annotagent never imports data-gatherer or the catalog; it reads catalog tables
as read-only files.

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md): free for noncommercial use, including
research, education, and use by nonprofits and government institutions.
Commercial use requires a separate license from DataTecnica.
