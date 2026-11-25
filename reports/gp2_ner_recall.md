# What SciLite and PubTator3 miss on GP2

*annotagent, Phase 1 evaluation, 2026-11-25. Companion to `entity_linking_gp2.md`.*

## TL;DR

- We built a **recall-oriented gold set** for the 66 GP2 sandbox papers. Claude agents annotated every
  full text **without seeing the tools' output**. A second, skeptical agent checked every entity the
  tools had not produced. Those were combined with the tool annotations the Nov 19 review had already accepted.
  Result: **6,723 gold items** (distinct paper × string × type), about 24k mentions.
- On the 36 papers where PubTator3 has full text, leaving out `resource`:
  - **PubTator3 finds 64%** of gold items (75% if boundary differences are allowed).
  - **SciLite finds 32%** (38%).
  - **The two together find 72%** (82%). Weighted by occurrences that is 85%, because they catch the frequent strings.
- **Resources are invisible to both tools.** Datasets, cohorts, programs and software (GP2, AMP-PD, NeuroBooster Array, gnomAD,
  PLINK) make up 29% of the gold, and the tools catch 2.5% of them. **"GP2" itself, as the program,
  appears in 64 papers and 1,263 times. Neither tool ever types it as a resource**, and SciLite tags it as a gene.
- **PubTator3 has no full text for 30 of the 66 papers:** 2 have only the abstract annotated and 28 have nothing at all. Across all 66
  papers its recall drops to 25%. **SciLite has no variants and PubTator3 has no GO terms**, so neither tool
  is complete on its own.
- Excluding resources, the main real misses are **disease subtypes and phenotypes** ("LRRK2-PD", "monogenic PD",
  "early-onset PD", "genetic PD", "motor fluctuations", "tremor"), **gene mentions in long lists**, **variant and haplotype
  notation** (MAPT H1/H2), and **GO molecular functions** ("kinase activity", "GCase activity").

## 1. How the gold set was built

| Step | What | Agents | Wall time | Subagent tokens |
|---|---|---|---|---|
| Blind annotation | 93 chunks (≤40k chars, section-aligned) of the 66 full texts. Each agent annotated every distinct entity string in its chunk with type, ID (looked up in local HGNC/MONDO/CHEBI/NCBITaxon/GO tables), count and context. **No tool annotations were shown.** | 93 + 2 redone | 22 min | 5.6M |
| Merge | Rows whose span text is not in the chunk are rejected: 0 of 7,677. Merged to 6,840 distinct items, of which 2,218 already matched a tool annotation the review had accepted. | — | seconds | — |
| Verification | 4,622 candidates (blind items the tools did not produce with that type) were checked by a skeptical agent with the full text, told to refute: 4,046 ok, 495 suspicious, 81 wrong. IDs were corrected where needed. | 75 + 1 retried | 11 min | 3.7M |

**Gold set** = tool items the Nov 19 two-agent review accepted (`ok`, or right type with wrong ID; 2,677) ∪
blind items the verifier confirmed (4,046).

Policy choices, applied the same way to every source:
- **Types:** gene_protein, variant, resource, cell_model, disease, chemical, organism and the three GO aspects.
  `method`, `accession` and `relation` (SciLite-only categories) are left out.
- **`resource`** = a *named* dataset, cohort, study, consortium, program, biobank, database, data platform,
  genotyping array or software tool. Funders acting only as funders, institutions, companies, clinical rating scales and
  assay names are **not** entities.
- **Person words are not organisms.** "patients", "participants", "women" and similar words are not organism mentions. PubTator3 tags them as *Homo sapiens* and the
  Nov 19 review accepted that, so those items were removed from the gold.
- **Re-typed fragments are dropped.** A tool span the review re-typed counts only if the blind annotator independently found it with
  that type. This dropped 49 fragments such as "Parkinson's" cut out of "Accelerating Medicines Partnership –
  Parkinson's Disease"; GP2 as a resource stays.
- `suspicious` candidates (495) are **excluded** from the gold.

**Units and matching:** the unit is a distinct normalized string per paper and type, as in the Nov 19 review.
*Strict* means a tool produced the same string with the same type. *Lenient* (`overlap`) also counts a same-type
tool span that contains, or sits inside, the gold string, which covers boundary differences.

## 2. Results

### Fair comparison: the 36 papers where PubTator3 has full text (3,455 gold items)

| Type | Gold items | SciLite | PubTator3 | Either tool | Either tool (lenient) | Either tool (occ.-weighted) | Blind annotator |
|---|---|---|---|---|---|---|---|
| **All except resource** | 2,629 | 0.323 | **0.642** | 0.718 | **0.817** | 0.850 | 0.884 |
| gene_protein | 602 | 0.671 | 0.650 | 0.761 | 0.791 | 0.922 | 0.934 |
| disease | 738 | 0.362 | 0.669 | 0.710 | 0.817 | 0.890 | 0.908 |
| variant | 879 | 0.000 | 0.714 | 0.714 | 0.858 | 0.733 | 0.879 |
| chemical | 198 | 0.384 | 0.702 | 0.818 | 0.869 | 0.853 | 0.803 |
| organism | 42 | 0.833 | 0.548 | 0.833 | 0.881 | 0.926 | 0.881 |
| cell_model | 17 | 0.000 | 0.765 | 0.765 | 0.941 | 0.885 | 0.765 |
| biological_process | 76 | 0.461 | 0.000 | 0.461 | 0.592 | 0.521 | 0.750 |
| cellular_component | 54 | 0.519 | 0.000 | 0.519 | 0.685 | 0.390 | 0.648 |
| molecular_function | 23 | 0.217 | 0.000 | 0.217 | 0.348 | 0.100 | 0.826 |
| **resource** | 826 | 0.025 | 0.000 | 0.025 | 0.047 | 0.016 | 0.985 |
| **All** | 3,455 | 0.252 | 0.489 | 0.553 | 0.633 | 0.685 | 0.909 |

### All 66 papers (6,723 gold items)

| | SciLite | PubTator3 | Either tool | Either tool (lenient) | Blind |
|---|---|---|---|---|---|
| All except resource | 0.365 | 0.356 | 0.583 | 0.664 | 0.908 |
| All | 0.266 | 0.254 | 0.421 | 0.483 | 0.932 |

The PubTator3 drop from 0.64 to 0.36 is **coverage, not tagging quality**. Across the 66 papers, PubTator3 has full
text for 36 and the abstract only for 2; the other 28 papers have no PubTator3 annotations at all.

### The blind annotator is not perfect either
Most of the gold comes from the blind annotator itself, so its 0.91–0.93 recall is inflated. Its honest recall is on the
**2,677 gold items that came from tool annotations confirmed by the Nov 19 review: 0.83**. It's strong on genes (0.89), diseases (0.88)
and variants (0.83), and weak on GO terms (biological process 0.45, cellular component 0.44, molecular function 0.18). The blind annotators
skipped many generic GO concepts that SciLite tags and the review accepted. **No single source is complete. The union is
the best estimate, and it's still an upper bound on every recall figure**, since anything all three sources missed is
absent from the gold.

## 3. What the tools miss (PubTator3 full-text papers, lenient matching)

1,268 of the 3,455 gold items are missed by both tools: 787 resources, 135 diseases, 126 genes/proteins,
125 variants, 63 GO terms, 26 chemicals, 5 organisms and 1 cell model.

| Type | Most frequent misses (papers / mentions) |
|---|---|
| resource | **GP2 (35 / 725)**, Global Parkinson's Genetics Program (34 / 89), AMP-PD (12 / 63), NBA / NeuroBooster Array (7 / 58), PD GENEration (6 / 50), MJFF GMPD (2 / 48), LARGE-PD (5 / 47), MDSGene (7 / 47) |
| disease | LRRK2-PD (5 / 48), monogenic PD (9 / 25), PARK-RAB32 (1 / 24), genetic PD (2 / 19), early-onset PD (8 / 13), motor fluctuations (8 / 11), tremor (2 / 9) |
| variant | MAPT haplotypes H1, H2, H2D, H2A, H1/H2 (1 paper, about 120 mentions) |
| gene_protein | long-tail single mentions in gene lists and tables (TMEM261, GUCA1B, IL33, ARGLU1…), typos ("LRKK2") |
| chemical | DNA / RNA and their long forms, lab reagents (BSA, Phos-tag, Alexa dyes) |

Across all 66 papers, the most frequent tool miss of any type is **GP2 the program: 64 papers, 1,263 mentions**.
SciLite tagged it as a gene once, and PubTator3 tags it as the gene *GP2*. Those are wrong-type items, so they don't count as hits.

## 4. What this means

- **For the catalog:** taken together, the two tools capture about 70–80% of named biomedical entities in GP2 papers, but
  almost **none of the resources**, which matter most for the catalog. Recognizing resources needs its own component.
  A dictionary of the catalog's own resource names and acronyms, plus in-paper abbreviation definitions, would cover
  most of the frequent misses (GP2, AMP-PD, NBA, PD GENEration, LARGE-PD…).
- **Disease subtypes** (gene-defined PD, onset-defined PD) are the biggest biomedical gap. They also connect to the linking
  report's granularity finding: the tools either miss them or link them to plain *Parkinson disease*.
- **For the linking evaluation:** the gold set gave a linking test of 2,631 mentions (`gp2_full`), including 786 spans the tools never
  found. The SapBERT + Qwen3 reranker links 88% of those correctly, against 49% for exact match. See section 6 of
  `entity_linking_gp2.md`.

## 5. Caveats

- **Silver, not expert, gold.** Every label comes from Claude agents: annotator plus verifier, and for tool spans, reviewer plus
  verifier. A human check of a stratified sample of about 150–200 items, weighted toward `resource` and disease subtypes, is needed
  before quoting these numbers externally.
- **Policy decisions move the numbers.** Counting software and genotyping arrays as `resource` and leaving out person words as organisms are
  choices. Resources are reported separately, and "all except resource" is the headline for that reason.
- **The unit is distinct strings, not positions.** A tool that finds "PD" once in a paper gets credit for the whole paper.
  Occurrence-weighted figures are approximate, because occurrence counts come from agents and tools, not from aligned offsets.
- **Two operational incidents, both handled:**
  - Two blind-annotation outputs were overwritten by parallel agents sharing a scratch file. Both were detected by
    content checks and redone with isolated scratch folders.
  - One verification chunk (PMC12462683) was stopped by a safety classifier and succeeded on retry.

## Files (`data/review/gp2/blind/`, gitignored)

- `chunks/`, `annotations/`: blind annotation inputs and per-chunk outputs.
- `blind_annotations.tsv`: merged blind items. `rejected_blind.tsv`: empty.
- `candidates_checked.tsv`: every candidate miss with the verifier's verdict, type, ID and reason.
- `gold_recall.tsv`: the gold set, one row per item, with hit flags per source (strict, span-only, lenient).
- `recall_summary.tsv`: the tables above. `tool_misses_top.tsv`: misses ranked by occurrences.

Reproduce: `annotagent blind-prep` → `workflows/gp2-blind-annotation.js` → `annotagent blind-candidates` →
`workflows/gp2-blind-verify.js` → `annotagent blind-score` (code in `src/annotagent/eval/blind.py`).
The repo commands reproduce this run's candidates and gold set exactly.
