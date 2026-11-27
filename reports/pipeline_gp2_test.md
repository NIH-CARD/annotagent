# End-to-end pipeline on the GP2 test set

*annotagent, 2026-11-27. First end-to-end run of `notebooks/pipeline.ipynb` (chunks → transform → route →
detect → link → adjudicate → output) on the 60 GP2 test papers. This is the baseline version, with none
of the follow-up fixes listed in section 5 applied.*

## TL;DR

- **Detection (finding and typing mentions):** recall **0.52** against **0.43** for SciLite and PubTator3
  combined, but precision is only **0.25** (F1 0.33).
  - **Resources** drive the gain: recall **0.57** against **0.02** for the tools.
  - The tools are still better on **genes** (0.83 vs 0.60) and **organisms** (0.81 vs 0.34).
- **Linking (choosing the ID):** **genes 96.9%** correct, cellular components 93%, chemicals 78%, diseases 76%.
  - Resources reach only 10%: most aren't in the CARD inventory, so there is nothing to link them to.
  - Variants are not given IDs in this version.
- **GP2 itself:** **all 1,140 "GP2" mentions in 59 papers are resolved as the program (`resource:GP2`)**,
  none as the gene. The GP2 gold set records an unusable ID for it (see section 4), so the linking table below
  doesn't count it.
- **Main weaknesses:** precision (the "none of these" option never fires), resources outside the inventory,
  missing variant IDs, and a few systematic wrong links.
- **Caveat:** these numbers are measured against a silver gold set, not human labels.

## 1. Setup

| | |
|---|---|
| Papers | the 60 GP2 test papers: every paper of the GP2 recall gold set except the 6 dev papers used to choose GLiNER settings (`eval/detect.py: gp2_dev_papers`). The meeting-report outlier (PMC13360760) has no gold and isn't included |
| Input | data-gatherer's snippets (`XMLParser.from_sections_to_corpus`, commit `618fb22`, `all-MiniLM-L6-v2` sizing), frozen in `data/chunks/gp2/` as annotagent `Chunk` records |
| Transform | drop snippets under 5 words and boilerplate sections (author index, author contributions/roles, competing interests, references); re-split snippets over 200 words; paper-level abbreviation table (Schwartz–Hearst) |
| Route | flag a unit for a type if GLiNER scores any span of that type ≥ 0.3, or a pattern matches (accessions, rsIDs, HGVS), or the section is "data availability", or a CARD-inventory acronym appears |
| Detect | GLiNER-biomed (`Ihor/gliner-biomed-base-v1.0`), label wording and threshold per type as chosen on dev data (`detection_selection.tsv`), in flagged units; plus pattern variants and CARD-inventory acronyms |
| Link: candidates | SapBERT top 20 over the full ontology of the type (HGNC, MONDO, CHEBI, GO), also queried with the paper's long form; dictionary lookup for NCBITaxon; CARD-inventory resources whenever the mention is an inventory acronym or name, whatever type detection gave it |
| Link: choice | KRISSBERT similarity between the mention in its sentence and each candidate's prototypes (ontology names, CRAFT training mentions, inventory descriptions). The chosen candidate decides the final type |
| Adjudicate | overlaps (keep the longest, then the best linked), one sense per paper, abbreviation consistency |
| Compute | one A100 (cluster Jupyter pod), 3 papers in parallel, about 50 min for the 60 papers |

**Gold:** the GP2 recall gold set (`reports/gp2_ner_recall.md`). It combines tool annotations accepted by the
Nov 19 review with blind Claude annotations confirmed by a verifier, so it is **silver**.
- **Detection** is scored on distinct (string, type) items per paper, as in that report.
- **Linking** is scored on detected items that have a gold ID:
  - ontology types against the `gp2_full` linking task, whose tool IDs are already mapped to HGNC, MONDO and the other targets;
  - resources and variants against the recall gold IDs.

## 2. Detection

| Type | Gold | Predicted | Precision | Recall | F1 | SciLite recall | PubTator3 recall | Both tools recall |
|---|---|---|---|---|---|---|---|---|
| gene_protein | 959 | 1,187 | 0.482 | 0.596 | 0.533 | 0.778 | 0.362 | **0.830** |
| disease | 1,240 | 1,187 | 0.591 | 0.566 | **0.578** | 0.398 | 0.381 | 0.598 |
| chemical | 369 | 301 | 0.621 | 0.507 | 0.558 | 0.455 | 0.369 | **0.683** |
| organism | 68 | 456 | 0.050 | 0.338 | 0.088 | 0.809 | 0.324 | **0.809** |
| biological_process | 207 | 642 | 0.106 | 0.329 | 0.160 | 0.348 | 0 | 0.348 |
| cellular_component | 131 | 641 | 0.092 | 0.450 | 0.153 | 0.519 | 0 | 0.519 |
| molecular_function | 41 | 100 | 0.220 | **0.537** | 0.312 | 0.268 | 0 | 0.268 |
| **resource** | 1,718 | 5,044 | 0.192 | **0.565** | 0.287 | 0.022 | 0 | 0.022 |
| variant | 1,107 | 2,400 | 0.182 | 0.395 | 0.249 | 0 | 0.403 | 0.403 |
| cell_model | 21 | 453 | 0.018 | 0.381 | 0.034 | 0 | 0.619 | 0.619 |
| **All** | 5,861 | 12,411 | **0.246** | **0.520** | 0.334 | 0.282 | 0.245 | 0.425 |
| All except variant | 4,754 | 10,011 | 0.261 | 0.549 | 0.354 | 0.347 | 0.208 | 0.430 |

- **Recall is above the tools overall,** almost entirely through **resources**. The pipeline also does better on
  molecular functions, and it matches the tools on diseases.
- **The tools remain better on genes, organisms, chemicals and cell lines,** and they are precise there. A
  combined detector would take the tools' spans for these types (see the pipeline design in the README).
- **Precision is low** because the pipeline over-predicts: 456 organism items against 68 in the gold, 453 cell
  lines against 21, about 1,400 GO items against 379, and 5,044 resources against 1,718. Generic words ("cohort",
  "genes", "genotyping") are both detected and linked.
- **Variants:** recall 0.40, level with PubTator3. These come from variants mentioned in running text. On at
  least one paper (PMC10962747), all 124 gold variants are in tables and none appear in the frozen snippets;
  whether data-gatherer's chunking leaves tables out is still being checked.
- **Precision against this gold is a lower bound,** because anything no source found is missing from the gold.

## 3. Linking

2,724 detected items have a gold ID.

| Type | Correct | Wrong | No ID ("none of these") | Gold ID unusable | Accuracy (excl. unusable) |
|---|---|---|---|---|---|
| gene_protein | 532 | 17 | 0 | 0 | **0.969** |
| cellular_component | 54 | 4 | 0 | 0 | 0.931 |
| chemical | 90 | 25 | 0 | 0 | 0.783 |
| disease | 370 | 116 | 0 | 0 | 0.761 |
| molecular_function | 22 | 7 | 0 | 0 | 0.759 |
| biological_process | 42 | 18 | 0 | 0 | 0.700 |
| organism | 12 | 8 | 1 | 0 | 0.571 |
| resource | 91 | 2 | 809 | 66 | 0.101 |
| variant | 0 | — | 433 | 0 | not linked in this version |

- **Most frequent wrong links:**
  - "PD" / "idiopathic PD" → MONDO:0015873 instead of Parkinson disease (MONDO:0005180), 10 items;
  - "levodopa" → CHEBI:57504 (the zwitterion) instead of CHEBI:15765;
  - "humans" → NCBITaxon:9605 (the genus *Homo*) instead of 9606 (*Homo sapiens*);
  - "sleep disturbances" → MONDO:0100081 instead of MONDO:0003406.
- **Resources:** 809 of 968 come out with no ID, because those resources (MDSGene, NeuroBooster Array, GP2 MN,
  MJFF GMPD, LARGE-PD, VarSome, …) aren't in the CARD inventory. The scorer counts all of them as misses.
- **Variants:** this version gives variants no ID. The 433 variant items above have no link at all, rather than a
  wrong link.
- **Not comparable with earlier numbers:** this is end-to-end linking on the pipeline's own detected spans.
  The earlier linking-on-given-spans results on `gp2_full` (SapBERT 0.86, LLM reranker 0.91,
  `reports/entity_linking_gp2.md`) measured a different setup.

## 4. Gold-set issue found along the way

When a tool mention was re-typed by the review (for example SciLite's "GP2", tagged as a gene, is really the
program), the gold item kept the **tool's original ID**: Q66810 for GP2, MeSH D010300 for "AMP PD". The
pipeline's correct `resource:GP2` therefore can't match. These 66 resource items are marked "gold ID unusable"
and left out of the accuracy figures above.

The fix belongs in `eval/blind.py` (`build_gold`): a re-typed item should take the reviewer's suggested ID, or
none. That would also change the resource rows of `reports/gp2_ner_recall.md`.

## 5. Planned fixes, each to be re-measured on this test set

1. **"None of these" that actually fires:** keep a link only if the chosen term's name is close to the mention
   (SapBERT similarity ≥ 0.80, or an exact dictionary or registry hit), and never link generic words. This
   targets precision and wrong links like "genotyping" → a GO term.
2. **Variant IDs:** rsIDs → `dbSNP:rs…`, HGVS-like notation → `HGVS:…`, with a fuller variant pattern
   (`p.Arg86*`, `c.1312G>T`, `G2019S`).
3. **Paper-local registry:** acronyms the paper defines and GLiNER calls resources (NBA = NeuroBooster Array, …)
   become link candidates. This targets the 809 resource items with no ID.
4. **Abbreviation table:** drop junk short forms ("Figure 1", "Group 2", "n=12"), and repair truncated long forms
   from the registry ("GP2" → "Genetics Program" becomes "Global Parkinson's Genetics Program"). Also normalise
   curly apostrophes, so that "Global Parkinson’s Genetics Program" matches the inventory name.
5. **The last notebook cell's ID check:** already replaced with the scoring used here.

Still open: whether tables are missing from data-gatherer's snippets, and the gold-set fix in section 4.

## 6. Caveats

- **The gold set is silver** (Claude-made). Differences of a few points mean little, and precision is a lower bound.
- **Detection is scored on distinct strings per paper, not positions.** Finding "PD" once credits the whole paper.
- **One configuration only:** the thresholds (route 0.3, GLiNER per-type thresholds from dev) were not tuned
  for this end-to-end setting.

## Reproduce

- **Notebook:** `notebooks/pipeline.ipynb`. Set `PIPELINE_PAPER=<PMCID>` to choose the paper.
- **Batch run** (on the cluster Jupyter pod, `deploy/k8s/jupyter-pod.yaml`): one `jupyter nbconvert --execute`
  per test paper, 3 in parallel.
- **Outputs:**
  - `data/pipeline/<PMCID>.annotations.tsv`, one file per paper;
  - `data/pipeline/gp2_test/annotations/` and `data/pipeline/gp2_test/scores.txt`, the pooled scores (local, not committed).
