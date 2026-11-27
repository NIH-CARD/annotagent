# Detection scorecard, round 1

*annotagent, 2026-11-27. Candidate detectors scored against SciLite and PubTator3 by the rules in
`reports/detection_eval_spec.md`. All settings (threshold per type, GLiNER label wording, OpenBioNER type
description) were chosen on dev papers only, then applied unchanged to test.*

## TL;DR

- **No single detector beats the tools on every type. The best choice depends on the type**, which supports the
  per-type orchestrator.
- **HunFlair2 is the best detector for the tools' own types:** genes, diseases, organisms and cell lines. On CRAFT
  genes it reaches F1 **0.81** (tools 0.76, GLiNER 0.69). It adds +0.17 gene recall to the tools, and 58% of what
  it adds is correct. It is also the fastest: 53 s for all 97 papers on an A100.
- **GLiNER-biomed is the best general-purpose detector** (CRAFT macro F1 **0.556**) and the only good option for
  cell types and GO. It is also the main source of variants beyond PubTator3.
- **OpenBioNER is precise but finds little:** CRAFT macro F1 0.353, with 0.66 precision and 0.27 recall. It is
  best only on **anatomy** (F1 0.70 vs GLiNER 0.59) and on GO cellular components (83% of its additions correct).
- **On GP2, the tools combined stay ahead (macro F1 0.591)**, but that benchmark favours them by construction
  (spec, rule 5). HunFlair2 is the closest detector (0.455) and the most useful addition there: genes +0.13
  recall, diseases +0.20, chemicals +0.19, cell lines +0.29.

## 1. Summary

Macro F1 averages the types equally. A type a detector doesn't produce counts as 0, which is why HunFlair2's
macro figure is low on CRAFT. "Gain" is the recall that SciLite ∪ PubTator3 ∪ detector reaches above
SciLite ∪ PubTator3 alone. "Additions correct" is the share of the detector's spans or items that neither tool
produced and that are in the gold.

| Detector | CRAFT macro F1 | CRAFT P / R | CRAFT gain | CRAFT additions correct | GP2 macro F1 | GP2 gain | GP2 additions correct | Types (CRAFT / GP2) | Papers/min (A100) |
|---|---|---|---|---|---|---|---|---|---|
| SciLite + PubTator3 | 0.401 | 0.72 / 0.38 | — | — | **0.591** | — | — | 7/8 · 7/7 | — |
| SciLite | 0.361 | 0.77 / 0.29 | — | — | 0.419 | — | — | 7/8 · 5/7 | — |
| PubTator3 | 0.304 | 0.38 / 0.28 | — | — | 0.407 | — | — | 4/8 · 6/7 | — |
| **GLiNER-biomed** | **0.556** | 0.57 / 0.56 | **+0.27** | 43% | 0.342 | **+0.16** | 14% | 8/8 · 7/7 | not timed* |
| GLiNER-medium | 0.509 | 0.56 / 0.48 | +0.23 | 43% | 0.352 | +0.15 | 22% | 8/8 · 7/7 | not timed* |
| **HunFlair2** | 0.360 | 0.40 / 0.36 | +0.04 | **60%** | **0.455** | +0.13 | **36%** | 4/8 · 5/7 | **110–132** |
| OpenBioNER-base-v2 | 0.353 | 0.66 / 0.27 | +0.17 | 56% | 0.260 | +0.11 | 11% | 8/8 · 7/7 | 6–7 |

\*The GLiNER runs predate the run-time log.

## 2. Per type, CRAFT test (span F1, human gold)

| Type | Tools | GLiNER-biomed | HunFlair2 | OpenBioNER | Best |
|---|---|---|---|---|---|
| gene_protein | 0.755 | 0.688 | **0.811** | 0.274 | HunFlair2 |
| disease | 0.683 | 0.613 | **0.692** | 0.397 | HunFlair2 ≈ tools |
| chemical | **0.522** | 0.501 | 0.502 | 0.097 | tools |
| organism | **0.913** | 0.711 | 0.879 | 0.382 | tools |
| cell_type | 0.024 | **0.680** | — | 0.262 | GLiNER |
| anatomy | 0.016 | 0.590 | — | **0.699** | OpenBioNER |
| sequence_feature | — | 0.283 | — | **0.317** | OpenBioNER ≈ GLiNER |
| GO (any aspect) | 0.291 | 0.379 | — | **0.394** | OpenBioNER ≈ GLiNER |

## 3. Per type, GP2 test (item F1, silver gold)

| Type | Tools | GLiNER-biomed | HunFlair2 | OpenBioNER | Best detector |
|---|---|---|---|---|---|
| gene_protein | **0.808** | 0.551 | 0.793 | 0.261 | HunFlair2 |
| disease | 0.615 | 0.617 | **0.665** | 0.344 | HunFlair2 |
| chemical | 0.672 | 0.538 | **0.711** | 0.228 | HunFlair2 |
| organism | **0.422** | 0.095 | 0.405 | 0.381 | HunFlair2 |
| cell_model | 0.578 | 0.031 | **0.611** | 0.212 | HunFlair2 |
| variant | **0.560** | 0.318 | — | 0.181 | GLiNER (as an addition: +0.27 recall) |
| GO (any aspect) | **0.482** | 0.244 | — | 0.211 | GLiNER |

## 4. What this means for the orchestrator

A first per-type assignment for the detection step. Each detector's output is added to the tools' annotations
for that type, never replacing them:

| Type | Add to SciLite + PubTator3 |
|---|---|
| gene_protein, disease, chemical, organism, cell_model | HunFlair2 |
| cell_type, GO, variant (beyond patterns) | GLiNER-biomed |
| anatomy | OpenBioNER, or GLiNER (simpler: one model fewer) |

The next measurement is this combination's own score: tools ∪ the chosen detector per type, on the same test
papers. A further question is whether adding only the high-confidence additions improves F1, not just recall.

## 5. Run notes

- **HunFlair2:** `flair`, model `hunflair2`, 200-word passages. Its tags (Gene, Disease, Chemical, Species,
  CellLine) map to our types. No score threshold, so "per_type" and "single" differ only by rounding.
- **OpenBioNER:** `disi-unibo-nlp/openbioner-base-v2` through IBM `zshot` 0.0.11. It needs `transformers<5`, and
  zshot imports `gliner`.
  - zshot cuts each passage to fit 512 tokens minus the longest type description, and its offset code crashed
    on the cut text, so passages are 60 words.
  - All 20,133 passages ran, none failed.
  - It gives each token a single type, so types compete for every word. This explains its low recall
    (genes: 1,705 predicted against 7,954 in the gold).
  - About 2% of its spans keep a trailing punctuation mark, which overlap scoring tolerates.
- **Compute:** both ran inside the cluster Jupyter pod (A100). A separate job couldn't be scheduled, because
  the shared volume can only be used from one machine at a time and that machine's GPUs were all taken.
- **Not yet run:** AIONER (PubTator3's own detector, TensorFlow 2.3), as round 1b.

## Reproduce

- Detections: `data/linking/detections/<corpus>/<detector>__<config>.tsv` (+ `.meta.json`), produced by
  `annotagent.cli link-gpu --config configs/linking/{hunflair2,openbioner}.yaml`
  (cluster: `deploy/k8s/job-detectors.yaml`).
- Scores: `annotagent detect-score` → `data/linking/scores/detection_{scores,summary,selection}.tsv`.
