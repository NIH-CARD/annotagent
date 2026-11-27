# CLAUDE.md

Conventions for working in this repo (mirrors the CARD Catalog).

## Scope
- Phase 1 is the evaluation harness only. Do not add specialists, training code or
  orchestration until asked. No speculative abstractions beyond current needs.
- annotagent and data-gatherer are independent: neither imports the other. Both are
  composed by the CARD Catalog; coupling is only through the contracts in
  `annotagent/schema.py` (`Chunk` in, `Annotation` out). Adapters between their formats
  live in the composer, not here. Exception: dev notebooks under `notebooks/` may import
  data-gatherer (in `.venv-notebooks`) to freeze its chunks into `data/chunks/`; package
  code and tests only read the frozen files.
- annotagent must not depend on the CARD Catalog. Catalog tables are read-only inputs
  located via `--catalog-dir` / `CARD_CATALOG_DIR`; never write there.
- Heavy ML deps (torch, transformers, peft, datasets) only in the `[train]` extra and never
  imported from base modules.
- Code copied from data-gatherer (MIT) must cite the source file and commit hash in a
  comment and be recorded in `NOTICE`.
- Training (later) must be compute-portable: YAML-configured runs, a Dockerfile,
  Hugging Face `datasets` format, no hardcoded cluster paths.

## Code
- `logger = logging.getLogger(__name__)` in every module; never `print()`.
  INFO for counts and paths in/out, WARNING for fallbacks, ERROR with `exc_info=True`.
- Google-style docstrings, one line per arg.
- `pathlib.Path` everywhere; project root from `annotagent.paths.PROJECT_ROOT` (derived from `__file__`).
- Read TSVs via `annotagent.io.read_tsv` (`dtype=str`, `.fillna("")`).
- Never silently drop rows: rejected rows go to `rejected_*.tsv` with a `_validation_errors`
  column (`annotagent.io.write_rejected`); adjudication writes `suppressed_*.tsv` with
  `_adjudication_reason`.
- Every annotation source must emit the contract in `annotagent/schema.py`. After changing
  the schema run `annotagent schema` and commit `schemas/annotation.schema.json`.
- Secrets only from env vars (`NCBI_API_KEY`, `ANTHROPIC_API_KEY`); see `.env.template`.
- Data, caches, checkpoints and `.env` are gitignored (`data/`).

## Tests
- `pytest` — light tests with small fixtures in `tests/fixtures/`; no network.
- The GP2 case must stay covered in abbreviation and adjudication tests.
