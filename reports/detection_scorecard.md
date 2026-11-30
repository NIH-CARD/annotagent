# Detection scorecard

*annotagent, 2026-11-28. Every candidate detector scored against SciLite and PubTator3 by the rules in
`reports/detection_eval_spec.md`. Settings (threshold per type, GLiNER label wording, OpenBioNER type description)
were chosen on dev papers only, then applied unchanged to test. Round 1: GLiNER base/medium, HunFlair2, OpenBioNER.
Round 2: GLiNER-biomed large and bi-large, scispaCy, AIONER, VANER2, and Claude Haiku alone (one prompt per paper).*

## TL;DR

- **No single tool wins every type.** A detector chosen per type, added to (or replacing) SciLite and PubTator3, is
  the right shape for the orchestrator.
- **On CRAFT (human gold, the honest benchmark), three detectors clearly beat the tools (macro F1 0.40):**
  - **GLiNER-biomed large 0.602.** Best overall; the only good option for sequence features and cell types.
  - **Claude Haiku alone 0.586,** with the highest precision of the broad detectors (0.71). One prompt per paper,
    about $0.01 per paper at list price.
  - **VANER2 0.547,** without GO or sequence features. Best on anatomy (0.79), diseases (0.73) and chemicals (0.59),
    and level with the best on genes (0.80).
- **On genes, the specialised taggers lead:** HunFlair2 0.81, VANER2 0.80, AIONER 0.79, against 0.76 for the tools.
- **On GP2, Claude Haiku scores highest (0.690) and VANER2 is the best non-LLM detector (0.604, tools 0.591).** Claude's
  GP2 score is inflated: the GP2 gold set is Claude-made.
- **AIONER (PubTator3's own detector), run by us on every paper,** reaches GP2 macro F1 0.49 against 0.41 for
  PubTator3's published annotations, mostly because PubTator3 has full text for only part of GP2.
- **Not useful here:** scispaCy (GP2 macro F1 at most 0.16) and OpenBioNER (precise but finds little).
- **Claude Haiku as a linker from memory is poor** (accuracy@1 0.38 on both benchmarks, against SapBERT's 0.80–0.84
  and 0.91 for the LLM reranker with candidates): it should choose among retrieved candidates, not recall IDs.

## 1. Summary

Macro F1 averages the types equally; a type a detector doesn't produce counts as 0, so detectors covering fewer types
score lower. "Gain" is the recall SciLite ∪ PubTator3 ∪ detector reaches above SciLite ∪ PubTator3. "Additions
correct" is the share of the detector's spans or items, not produced by either tool, that are in the gold.

| Detector | CRAFT macro F1 | CRAFT P / R | CRAFT gain | CRAFT additions correct | GP2 macro F1 | GP2 gain | GP2 additions correct | Types (CRAFT · GP2) |
|---|---|---|---|---|---|---|---|---|
| SciLite + PubTator3 | 0.401 | 0.72 / 0.38 | — | — | 0.591 | — | — | 7/8 · 7/7 |
| SciLite | 0.361 | 0.77 / 0.29 | — | — | 0.419 | — | — | 7/8 · 5/7 |
| PubTator3 | 0.304 | 0.38 / 0.28 | — | — | 0.407 | — | — | 4/8 · 6/7 |
| **GLiNER-biomed large** | **0.602** | 0.62 / 0.60 | **+0.30** | 48% | 0.414 | +0.19 | 21% | 8/8 · 7/7 |
| GLiNER-biomed bi-large | 0.589 | 0.63 / 0.57 | +0.28 | 51% | 0.400 | +0.19 | 23% | 8/8 · 7/7 |
| **Claude Haiku (one prompt per paper)** | 0.586 | **0.71** / 0.52 | +0.22 | 61% | **0.690**\* | +0.27 | 77%\* | 8/8 · 7/7 |
| GLiNER-biomed base | 0.556 | 0.57 / 0.56 | +0.27 | 43% | 0.342 | +0.16 | 14% | 8/8 · 7/7 |
| **VANER2** | 0.547 | 0.58 / 0.54 | +0.21 | **72%** | 0.604 | +0.17 | 52% | 6/8 · 6/7 |
| GLiNER medium | 0.509 | 0.56 / 0.48 | +0.23 | 43% | 0.352 | +0.15 | 22% | 8/8 · 7/7 |
| AIONER (PubMedBERT) | 0.356 | 0.39 / 0.36 | +0.04 | 57% | 0.491 | +0.15 | 33% | 4/8 · 6/7 |
| AIONER (Bioformer) | 0.363 | 0.38 / 0.37 | +0.04 | 55% | 0.478 | +0.15 | 31% | 4/8 · 6/7 |
| HunFlair2 | 0.360 | 0.40 / 0.36 | +0.04 | 60% | 0.455 | +0.13 | 36% | 4/8 · 5/7 |
| OpenBioNER | 0.353 | 0.66 / 0.27 | +0.17 | 56% | 0.260 | +0.11 | 11% | 8/8 · 7/7 |
| scispaCy BioNLP13CG | 0.410 | 0.51 / 0.38 | +0.17 | 47% | 0.140 | +0.05 | 4% | 7/8 · 5/7 |
| scispaCy CRAFT model | (leaked)† | | | | 0.160 | +0.04 | 8% | 5/8 · 3/7 |

\* Circular: the GP2 gold set is Claude's blind annotations plus tool annotations Claude accepted on review.
† Trained on CRAFT; its CRAFT score is not a test result.

VANER2 is shown with one threshold for all types (its per-type selection on 6 GP2 dev papers overfits: 0.561).
Claude, AIONER, HunFlair2 and scispaCy give no score, so their per-type and single settings are identical.

## 2. Per type, CRAFT test (span F1, human gold, 30 papers)

| Type | Tools | GLiNER large | Claude Haiku | VANER2 | HunFlair2 | AIONER (PubMedBERT) | Best |
|---|---|---|---|---|---|---|---|
| gene_protein | 0.755 | 0.726 | 0.778 | 0.800 | **0.811** | 0.794 | HunFlair2 ≈ VANER2 |
| disease | 0.683 | 0.590 | 0.685 | **0.729** | 0.692 | 0.646 | VANER2 |
| chemical | 0.522 | 0.524 | 0.507 | **0.594** | 0.502 | 0.498 | VANER2 |
| organism | **0.913** | 0.757 | 0.773 | 0.831 | 0.879 | 0.905 | tools ≈ AIONER |
| cell_type | 0.024 | **0.755** | 0.617 | 0.630 | — | — | GLiNER large |
| anatomy | 0.016 | 0.677 | 0.680 | **0.788** | — | — | VANER2 |
| sequence_feature | — | **0.357** | 0.267 | — | — | — | GLiNER large |
| GO (any aspect) | 0.291 | **0.426** | 0.378 | — | — | — | GLiNER large |
| — cellular_component | — | 0.417 | **0.480** | — | — | — | Claude |
| — biological_process | — | **0.400** | 0.375 | — | — | — | GLiNER large |
| — molecular_function | — | 0.084 | **0.113** | — | — | — | (all poor) |

Exact-boundary F1 over all types: VANER2 0.55, Claude 0.52, tools 0.42, GLiNER large 0.42, AIONER 0.42.

## 3. Per type, GP2 test (item F1, silver gold, 60 papers)

| Type | Tools | Claude Haiku\* | VANER2 | HunFlair2 | AIONER (PubMedBERT) | GLiNER large | Best non-LLM |
|---|---|---|---|---|---|---|---|
| gene_protein | 0.808 | 0.898 | **0.877** | 0.793 | 0.786 | 0.679 | VANER2 |
| disease | 0.615 | 0.776 | **0.687** | 0.665 | 0.649 | 0.626 | VANER2 |
| chemical | 0.672 | 0.666 | **0.718** | 0.711 | 0.690 | 0.560 | VANER2 |
| organism | 0.422 | 0.374 | **0.505** | 0.405 | 0.391 | 0.244 | VANER2 |
| variant | 0.560 | 0.867 | **0.680** | — | 0.546 | 0.406 | VANER2 |
| cell_model | 0.578 | 0.667 | **0.757** | 0.611 | 0.373 | 0.057 | VANER2 |
| GO (any aspect) | **0.482** | 0.580 | — | — | — | 0.328 | tools |

\* Circular (see section 1).

## 4. Time and cost

Measured run times, excluding installs and model downloads. GPU is one A100. Claude's time is the sum of its calls'
model time, run 8 in parallel.

| Detector | Device | CRAFT, 97 papers | GP2, 66 papers | Papers per minute |
|---|---|---|---|---|
| HunFlair2 | GPU | 53 s | 30 s | ~120 |
| scispaCy (each model) | CPU | ~75 s | ~48 s | ~80 |
| GLiNER-biomed bi-large | GPU | ~90 s per wording | ~80 s per wording | ~25–65 |
| GLiNER-biomed large | GPU | ~115 s per wording | ~95 s per wording | ~14–50 |
| VANER2 (8B Llama encoder) | GPU | 340 s | 202 s | ~18 |
| OpenBioNER | GPU | ~470 s per description set | ~267 s per description set | ~6–15 |
| AIONER Bioformer | CPU‡ | 34 min | 19 min | ~3 |
| AIONER PubMedBERT | CPU‡ | 75 min | 35 min | ~1.5 |
| Claude Haiku | API | 30 test papers: 23 min of model time, $0.29 | 60 test papers: 19 min, $0.34 | ~1.3 per call stream; ~10 with 8 in parallel |

‡ TensorFlow 2.3 doesn't support A100/H100, so AIONER ran on CPU, with both models in parallel. On a supported GPU it
would be much faster.

Claude's cost is the CLI's list-price figure: about $0.63 for 90 papers, roughly $0.007 per paper. At catalog scale
(say 100,000 papers) that is about $700, and the calls parallelise freely.

## 5. What this means for the orchestrator

A per-type assignment, from CRAFT (human gold) where it can decide and from GP2 where CRAFT has no such type:

| Type | Detector to add | Runner-up |
|---|---|---|
| gene_protein | VANER2 or HunFlair2 | AIONER, Claude |
| disease, chemical, anatomy, cell_model, variant | VANER2 | Claude |
| organism | the tools (already 0.91) | AIONER |
| cell_type, sequence_feature, GO | GLiNER-biomed large | Claude |

Claude Haiku is a strong general detector at low cost and should be a candidate in every type, especially where
context decides (the GP2-style collisions, GO cellular components). Two caveats: its strings must be mapped back to
positions (done here by exact search, which also tags occurrences it didn't mean), and its GP2 numbers can't be
trusted until GP2 has human labels.

Next measurement: the combined output (tools + the chosen detector per type, and the same without the tools) on
the same test papers.

## 6. Claude Haiku as a linker

Same mentions and gold IDs as the linking scorecard (`annotagent link-score`): CRAFT test, 35,118 mentions (8,296
distinct per paper), and GP2, 2,629 mentions. One prompt per paper (`scripts/claude_link.py`): the article, then its
numbered mentions with their target ontology; Claude gives a CURIE or NONE for each, **from memory, with no candidate
list**. The other methods are as reported in `reports/entity_linking_gp2.md`.

| Accuracy@1 | CRAFT test | GP2 | GP2, tool-missed mentions | GP2, not in dictionary |
|---|---|---|---|---|
| SapBERT (retrieval) | **0.804** | 0.843 | 0.770 | 0.618 |
| LLM reranker over SapBERT candidates | 0.665 | **0.907** | **0.883** | **0.787** |
| KRISSBERT | 0.678 | 0.826 | 0.758 | 0.600 |
| Exact dictionary match | 0.553 | 0.652 | 0.492 | 0 |
| **Claude Haiku, from memory** | 0.381 | 0.377 | 0.299 | 0.314 |
| SciLite / PubTator3 (their own IDs) | 0.128 / 0.120 | 0.324 / 0.271 | 0 | 0.136 / 0.159 |

- **Claude answered only about half the mentions** (coverage 0.53 CRAFT, 0.55 GP2); the rest it marked NONE, as
  asked. Of the IDs it did give, about 70% were right (0.72 CRAFT, 0.68 GP2), so roughly 3 in 10 are plausible
  but wrong.
- **Where memory works:** NCBITaxon on GP2 (0.92: humans, mice, a handful of common species) and GO on GP2 (0.72).
- **Where it fails:** numeric identifiers in large ontologies: Protein Ontology 0.01, HGNC 0.29, MONDO 0.31,
  ChEBI 0.36. HGNC is the clearest case: SapBERT gets 0.97 and the reranker 0.99.
- **Conclusion:** Claude is a good *chooser* (the reranker, with candidates in front of it, is the best GP2 linker)
  and a poor *recaller* of IDs. In the orchestrator it should pick among retrieved candidates, never produce IDs.
- **Cost:** $0.33 (CRAFT) and $0.31 (GP2) at list price; 23 and 19 minutes of model time.

## 7. Run notes

- **Claude Haiku (detection):** `scripts/claude_detect.py`, model `claude-haiku-5-5` through the `claude` CLI
  (`claude -p`, no tools), effort medium. One call per paper: the type definitions OpenBioNER also got, then the full
  text. It returns distinct (mention, type) pairs as JSON; each mention is mapped to every word-bounded exact
  occurrence in the text (`detectors.spans_from_strings`). Raw answers: `data/linking/claude/<corpus>/<paper>.json`.
- **VANER2:** Llama-3.1-8B-Instruct + VANER2 adapters, torch 2.3.1, run without `torch.compile` (it fails without a
  passwd entry for the pod user and falls back to eager mode). Its Anatomy and CellType heads map to our types; it has
  no GO or sequence-feature heads.
- **AIONER:** ncbi/AIONER in TensorFlow 2.3 / Python 3.6, CPU. Installing it took prebuilt packages only, plus
  `contextvars` built from source, which has no Python 3.6 wheel.
- **scispaCy:** 0.5.5 with spaCy 3.7 and numpy 1.26.4 (its wheels need numpy 1.x).
- **GLiNER-biomed large / bi-large:** same wordings, thresholds and scoring as base.
- **OpenBioNER:** IBM `zshot` 0.0.11 needs `transformers<5` and imports `gliner`; passages are 60 words because zshot
  left-truncates longer ones and crashes on the cut text.
- **Compute:** GPU jobs on the cluster (`deploy/k8s/job-detectors.yaml`, `job-detectors2.yaml`, `job-vaner2.yaml`),
  each step logging failures and continuing so jobs finish without a connection.

## 8. Qwen3-30B-A3B alone (open weights): not usable on whole papers yet

Same prompt and type definitions as Claude Haiku (`linking/llm_detect.py`, stage `llm_detect`), whole paper per
prompt, `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` with vLLM on one A100 (about 25–45 min for the 90 papers). Two runs:

| Run | Output form, decoding | Answers hitting the output limit | CRAFT macro F1 | GP2 macro F1 |
|---|---|---|---|---|
| 1 (`qwen3-30b-a3b-greedy`) | list of {text, type}, greedy, 12k tokens | 61 / 90 | 0.285 | 0.291 |
| 2 (`qwen3-30b-a3b`) | {type: [mentions]}, compact JSON, temperature 0.7 + presence penalty 1.0, 16k tokens | 71 / 90 | 0.346 | 0.224 |
| Claude Haiku, for reference | list of {text, type} | 0 / 90 | 0.586 | 0.690 |

**Neither run measures what Qwen can do; both measure how it fails on a long, exhaustive list:**
- **Run 1, greedy decoding,** falls into repetition loops: one string repeated until the limit ("p.Gly2019Ser" ×457,
  a Michael J. Fox Foundation URL typed as an organism ×288).
- **Run 2, with the presence penalty,** stops repeating but drifts into inventing variants instead ("expression stand",
  "expression podium", "expression dais"; "GBA1 HNF1β", "GBA1 HNF3γ"). Invented strings rarely occur in the text, so
  they are dropped. The real damage is that the list ends before the paper is covered, and type labels drift
  (e.g. "cerebellar ataxia" under chemical).

### 8b. Qwen3-30B-A3B on passages (run 3, `qwen3-30b-a3b-passages`)

Each paper is cut into the same ~200-word passages GLiNER gets (`gliner.chunk_text`, at sentence/line breaks;
2,706 prompts for the 90 papers). The prompt is the shared one, worded for a passage. Decoding is greedy with no
penalty, up to 2,048 output tokens. Mentions are matched only inside their own passage, then the spans are merged
per paper (config `configs/linking/llm-detect-passages.yaml`). The run took about 6 min on one A100, and 97 of the
2,706 answers (3.6%) hit the limit. Claude Haiku was rerun with exactly the same passages and prompt
(`scripts/claude_detect.py --passages`: 2,706 calls, none failed, $2.83, 24 min wall time with 16 parallel calls).

| Detector | CRAFT macro F1 (P / R) | GP2 macro F1 (P / R) | papers/min |
|---|---|---|---|
| Qwen3-30B passages | 0.536 (0.652 / 0.461) | 0.407 (0.346 / 0.569) | 15–16 |
| Claude Haiku passages | 0.604 (0.703 / 0.556) | 0.640 (0.580 / 0.758) | 0.3–0.5 (serial model time) |
| Qwen3-30B whole paper, best run | 0.346 | 0.291 | 2–3 |
| Claude Haiku, whole paper | 0.586 (0.714 / 0.521) | 0.690 (0.746 / 0.656) | 1.3–3.2 |
| GLiNER-biomed large (per type) | 0.602 | 0.414 | 14–17 |
| VANER2 | 0.550 | 0.604 (single) | 17–20 |

- **Same protocol for both models (passages):** Qwen is 0.07 behind Claude Haiku on CRAFT and 0.23 behind on GP2.
  Most of the GP2 gap is the model, not the protocol.
- **Passages help Claude on CRAFT and cost it on GP2.**
  - CRAFT: 0.586 to 0.604.
  - GP2: 0.690 to 0.640. Recall rises (0.66 to 0.76) but precision falls (0.75 to 0.58).
  - The GP2 precision drop is concentrated in organism (0.42 to 0.19), chemical (0.80 to 0.56), cell_model and
    GO, the same types where Qwen goes wrong. Without the whole paper, both models mistake abbreviations and
    population labels for entities.
  - Per-paper Claude reads more text per decision; per-passage Claude finds more.
- **Splitting into passages fixes the failure mode.** F1 rises by 0.19 on CRAFT and 0.12 on GP2, and Qwen becomes
  as fast as GLiNER.
- **GP2 recall is close to Claude's** for genes (0.81 vs 0.86) and variants (0.79 vs 0.81).
- **Precision is the gap on GP2.** Qwen predicts 1,135 chemicals against 369 in the gold, and 248 organisms
  against 68. A passage often lacks the sentence that defines an abbreviation, so the model guesses:
  - chemical: "MAF" (minor allele frequency), "AAO" (age at onset), "OR", "p-value", alleles "T" and "C";
  - organism: ancestries "EUR", "EAS", "SAS", "Greek".
- **Cheap fixes to try next:**
  - put the paper's abbreviation table (`rules/abbreviations.py`) in each passage prompt;
  - drop one-character mentions;
  - add the population-label and statistics exclusions to the type definitions.

## Reproduce

- Detections: `data/linking/detections/<corpus>/<detector>__<config>.tsv` + `.meta.json` (run time, device, papers;
  cost for Claude).
- Scores: `annotagent detect-score` → `data/linking/scores/detection_{scores,summary,selection}.tsv`.
