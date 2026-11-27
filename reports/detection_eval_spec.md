# Detection step: evaluation spec

*annotagent, 2026-11-27. How candidate detectors (span finding + typing, no IDs) are scored against each other
and against SciLite / PubTator3. The goal is to **improve the tools' annotations**, so the tools are baselines
and "gain over the tools" is a headline number. Resources (datasets, cohorts, programs) are out of scope.*

## Data

| Benchmark | Papers | Gold | Unit | Role |
|---|---|---|---|---|
| **CRAFT test** | 30 (split from `data/corpus/craft/manifest.tsv`) | human, with offsets | mention (overlap) | **primary** |
| **GP2 test** | 60 (all GP2 recall-gold papers minus the 6 dev papers, `eval/detect.py: gp2_dev_papers`) | silver (`review/gp2/blind/gold_recall.tsv`) | distinct (string, type) per paper | target domain |
| CRAFT dev / GP2 dev | 7 / 6 | as above | as above | **only** for choosing thresholds, label wordings and type descriptions |

**Inputs:**
- **GP2:** data-gatherer's frozen chunks (`data/chunks/gp2/`, the `Chunk` contract), as the CARD Catalog will provide them.
- **CRAFT:** its own article texts, because the gold offsets refer to them.
- **Every detector gets the same input.**

**Types:**
- **CRAFT:** gene_protein, disease, chemical, organism, cell_type, anatomy, sequence_feature, GO (any aspect, plus per aspect).
- **GP2:** gene_protein, disease, chemical, organism, variant, cell_model, GO aspects.
- **Mapping:** each detector's own labels are mapped once to these types. A type a detector doesn't cover counts as recall 0 for that detector, but is listed in its type coverage, so the gap is explicit.

## Metrics

**Primary: macro span F1.** For each type, a predicted span is a true positive if it overlaps a gold mention of
the same type (CRAFT); on GP2, if its normalised string matches a gold item of the same type in the same paper.
The F1 values are averaged over the benchmark's types, each type weighted equally. Reported separately for
CRAFT test and GP2 test, never pooled.

**Secondary:**

| Metric | Definition | Why |
|---|---|---|
| Per-type precision, recall, F1 | as above | where a detector wins |
| Micro F1 | pooled over types | volume-weighted view |
| **Gain over the tools** | recall(SciLite ∪ PubTator3 ∪ detector) − recall(SciLite ∪ PubTator3), per type and macro | does the detector add what the tools miss? |
| **Precision of additions** | share of the detector's spans or items, not produced by either tool, that are in the gold | are the additions usable? |
| Exact-boundary F1 (CRAFT) | identical offsets | how much boundary cleanup linking will need |
| Throughput | papers per minute and characters per second on one A100 (or CPU, stated), from the run log | cost at catalog scale |
| Model size, licence | parameters; licence of code and weights | can it ship |
| Type coverage | which of our types the detector produces at all | gaps |

## Fairness rules

1. **Choices on dev only.** Thresholds (one per type), label wordings (GLiNER) and type descriptions
   (OpenBioNER) are chosen on CRAFT dev and GP2 dev by best per-type F1, then applied unchanged to test. For
   detectors without a score, the default output is used.
2. **Same text, same scorer** for every detector, including SciLite and PubTator3. The tools' existing
   annotations are scored on the same test papers.
3. **One run per configuration.** No re-running on test after looking at test numbers.
4. **Silver-gold caveat:** GP2 numbers are measured against Claude-made labels. Differences under about 2–3 points
   are not meaningful; GP2 precision is a lower bound.
5. **GP2 favours the tools by construction.** About half of the GP2 gold was built by reviewing SciLite and
   PubTator3's own annotations, so the tools' GP2 scores are inflated. CRAFT (independent human gold) is the
   unbiased comparison, which is why it is primary.

## Candidates, round 1

| Detector | Kind | Licence | Notes |
|---|---|---|---|
| SciLite, PubTator3 | existing tools | n/a | baselines (PubTator3 has full text for only part of GP2) |
| GLiNER-biomed, GLiNER-medium | zero-shot span model | Apache-2.0 | already run |
| OpenBioNER-base-v2 | zero-shot, from type descriptions | MIT | via IBM `zshot`; needs a description per type |
| HunFlair2 | supervised tagger | MIT (flair) | gene, disease, chemical, species, cell line |
| AIONER (Bioformer / PubMedBERT) | supervised all-in-one tagger | MIT | PubTator3's own detector; TensorFlow 2.3 code, run as a separate tool |

Round 2, if needed: GNorm2 for genes (licence to check), VANER2 and LLM taggers.

## Outputs

- `data/linking/detections/<corpus>/<detector>__<config>.tsv`, one per run.
- A sidecar `.meta.json` per run with runtime and device.
- `annotagent detect-score` produces `data/linking/scores/detection_scores.tsv` (all metrics) and
  `detection_selection.tsv` (the dev choices). A results report follows the run.
