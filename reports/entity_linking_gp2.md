# Entity linking on GP2: what the experiments show

*annotagent, Phase 1 evaluation. Results as of commit `38aa8c2` (2026-11-23).
CRAFT is the external reference; this report is about what the GP2 numbers imply.*

## TL;DR

- On the GP2 sandbox, the best pipeline (**SapBERT candidates + Qwen3 LLM reranker**) links
  **94.2%** of mentions to the right ontology term at rank 1. This rises to **96.9%** when weighting by
  how often each mention occurs, and to **97.8%** when a pick one to three steps up or down the hierarchy also counts.
- The tools the CARD Catalog uses today score **46.8% (PubTator3)** and **50.6% (SciLite)** on
  the same mentions. Both leave about half the mentions unlinked to a usable ID.
- **Finding candidates is nearly solved on GP2:** the right term is among the top 10 candidates for **98.9%** of mentions.
  Most remaining errors are choosing the wrong term from a correct candidate list, and many of
  those are **granularity disagreements with the silver gold**, not real mistakes (e.g. "EOPD" →
  *early-onset Parkinson disease* vs gold *Parkinson disease*).
- **Caveat that matters for GP2:** these are *linking-on-given-spans* results. They do **not**
  measure the original GP2 problem, where the program acronym "GP2" gets tagged as a gene. That is a span typing
  and disambiguation problem, and it is out of scope for this test (see [What this does not measure](#what-this-does-not-measure)).

- **Update (2026-11-25):** on the extended `gp2_full` test (2,631 mentions, including 786 spans neither tool
  found), the reranker reaches **0.907** acc@1 overall and **0.883 on the spans the tools missed**. Exact match gets 0.492 on those spans. See [section 6](#6-extended-test-linking-on-spans-the-tools-never-found-gp2_full-2026-11-25).

## 1. Setup

### Task
Given a mention span and its sentence context, return a ranked list of IDs from the target
ontology. The spans are given (no NER), so this isolates **normalization / entity linking**.

### Corpora

| | CRAFT v5 (gold) | GP2 sandbox (silver) |
|---|---|---|
| Papers | 97 (mouse genetics, full text) | 66 papers linked to GP2 in the CARD Catalog |
| Mentions scored | 116,978 annotations | 1,769 (paper, span, ontology) items, 716 distinct strings, ~10k occurrences |
| Gold source | Expert human annotation | LLM review of SciLite + PubTator3 annotations (see below) |
| Ontologies | CHEBI, CL, GO, MONDO, NCBITaxon, PR, SO, UBERON | HGNC (827), MONDO (532), CHEBI (148), NCBITaxon (135), GO (127) |

**How GP2 silver gold is built** (`data/review/gp2/`, `src/annotagent/linking/tasks.py`):
- **Review (2026-11-19):** the 5,793 SciLite + PubTator3 annotations were split into 85 chunks.
  For each chunk, a Claude agent **read the paper's full text** and judged every annotation:
  `ok` / `suspicious` / `wrong`, with an issue code, suggested type, suggested ID and a reason
  citing the text. A second, skeptical agent re-checked every `wrong`/`suspicious` verdict.
- **Judging only, no new annotations:** the reviewers judged only spans the two tools proposed. They
  could not add mentions the tools missed, so the full text was context for judging each item, not an independent annotation.
- **Gold ID:** the tool's ID if the final verdict is `ok`, or the reviewer's suggested ID if the issue is
  `wrong_id`. Both are mapped into the target ontology through crosswalks (MeSH→MONDO etc.). 3,521 review items had no usable gold and are in
`data/linking/tasks/rejected_gp2.tsv`. The two largest groups are types with no target ontology
(variants, accessions, methods) and items judged `not_entity` / `wrong_type`.

Two consequences for reading the GP2 numbers:
1. GP2 covers only spans that SciLite or PubTator3 found. Mentions both tools missed are not in it.
2. When a tool's ID was accepted as `ok`, the gold inherits **that tool's granularity**, often MeSH's.
   PubTator3 linked "EOPD" to MeSH *Parkinson Disease*, the reviewer accepted it as correct, and so
   the gold is *Parkinson disease* rather than *early-onset Parkinson disease*.

### Methods compared

| Method | What it does | Compute |
|---|---|---|
| `exact` | Case-insensitive exact name/synonym lookup. Behaves like SchemaLink's matcher | CPU |
| `sieve` | Multi-pass dictionary sieve (D'Souza & Ng 2015): exact → normalized → abbreviation long form → … | CPU |
| `sapbert` | `SapBERT-from-PubMedBERT-fulltext` nearest neighbours over **all names in the full ontologies** | 1 GPU |
| `sapbert_abbrev` | `sapbert`, but abbreviations are first expanded with the long form defined in the paper (Schwartz–Hearst) | 1 GPU |
| `gen_sieve` | Qwen3-30B-A3B writes the standard term name, then `sieve` grounds it | 1 GPU |
| `gen_sapbert` | Same generated name, grounded by SapBERT | 1 GPU |
| `llm_rerank` | Qwen3-30B-A3B picks among ≤20 candidates pooled from SapBERT + sieve + generated name | 1 GPU |
| `pubtator3` | PubTator3's own normalized IDs on the same spans, mapped into the target ontology | (precomputed) |
| `scilite` | Europe PMC SciLite's own IDs on the same spans, mapped into the target ontology | (precomputed) |

### Metrics
- **acc@1:** the top-1 prediction is a gold ID. This is the main metric.
- **r@10:** a gold ID is among the top 10 predictions. This is the ceiling a reranker can reach.
- **acc@1-hier:** the top-1 prediction is a gold ID, or an `is_a` ancestor/descendant within 3 hops. This credits granularity choices.
- **coverage:** the method returned any prediction.
- **Lexical stratum:** `in_dictionary` means the span text equals a name of a gold term. `not_in_dictionary` means
  it doesn't, so plain string lookup can't solve it. **This is the stratum that separates the methods.**

GP2 metrics count each (paper, span, ontology) item once unless marked "occurrence-weighted".

## 2. GP2 results

### Overall

| Method | acc@1 | acc@1 (occurrence-weighted) | acc@1 (avg over distinct strings) | r@10 | acc@1-hier | coverage |
|---|---|---|---|---|---|---|
| exact (SchemaLink-like) | 0.743 | 0.837 | 0.727 | 0.750 | 0.764 | 0.773 |
| sieve | 0.811 | 0.866 | 0.797 | 0.818 | 0.833 | 0.843 |
| sapbert | 0.903 | 0.950 | 0.852 | 0.972 | 0.954 | 1.000 |
| sapbert_abbrev | 0.908 | 0.950 | 0.858 | 0.979 | 0.959 | 1.000 |
| gen_sieve | 0.886 | 0.937 | 0.861 | 0.890 | 0.911 | 0.933 |
| gen_sapbert | 0.910 | 0.956 | 0.865 | 0.975 | 0.955 | 1.000 |
| **llm_rerank** | **0.942** | **0.969** | **0.907** | **0.989** | **0.978** | 1.000 |
| pubtator3 | 0.468 | 0.638 | 0.356 | 0.468 | 0.472 | 0.484 |
| scilite | 0.506 | 0.372 | 0.545 | 0.506 | 0.509 | 0.538 |

The ranking is the same under every weighting. The reranker leads by 3–5 points over the best
retrieval-only method.

### Where the difficulty is: mentions not in the dictionary

442 of the 1,769 GP2 mentions (25%) are not a name or synonym of their gold term.

| Method | in_dictionary (n=1,327) | not_in_dictionary (n=442) |
|---|---|---|
| exact | 0.990 | 0.000 |
| sieve | 0.990 | 0.274 |
| sapbert | 0.965 | 0.717 |
| sapbert_abbrev | 0.962 | 0.747 |
| gen_sapbert | 0.946 | 0.799 |
| **llm_rerank** | 0.972 | **0.851** |
| pubtator3 | 0.451 | 0.518 |
| scilite | 0.575 | 0.299 |

- On dictionary names, cheap lookup is already near perfect (0.99). Neural methods lose 2–4
  points there by over-thinking, e.g. picking *L-lysine* for "lysine".
- On everything else, the reranker is **3× better than the sieve** and 10 points above SapBERT.
  This is where an exact-match approach like SchemaLink fails outright: it scores 0.

### By ontology (acc@1)

| Target | n | exact | sieve | sapbert_abbrev | gen_sapbert | llm_rerank | pubtator3 | scilite |
|---|---|---|---|---|---|---|---|---|
| HGNC (genes) | 827 | 0.896 | 0.948 | 0.972 | 0.976 | **0.998** | 0.488 | 0.414 |
| MONDO (diseases) | 532 | 0.598 | 0.692 | 0.885 | 0.846 | **0.900** | 0.602 | 0.502 |
| CHEBI (chemicals) | 148 | 0.899 | 0.905 | 0.790 | 0.784 | 0.831 | 0.000 | 0.899 |
| NCBITaxon (organisms) | 135 | 0.259 | 0.259 | 0.689 | 0.963 | **0.985** | 0.763 | 0.333 |
| GO | 127 | 0.685 | 0.898 | **0.961** | 0.835 | 0.835 | 0.000 | 0.850 |

- **Genes are solved:** 0.998. Gene symbols are the largest GP2 category, and the reranker gets
  essentially all of them.
- **Diseases are the hardest and matter most for GP2.** 49 of the reranker's 103 errors are MONDO
  mentions not in the dictionary: subtypes, phenotypes and abbreviations (EOPD, LOPD, LID,
  parkinsonism).
- **Organisms:** SapBERT alone struggles ("mice", "E. coli DH5α"). Asking the LLM for the standard
  name fixes it (0.69 → 0.96).
- **CHEBI and GO:** the dictionary sieve or SapBERT beat the reranker. Section 3 explains why. A per-ontology choice
  of method would already gain a little.
- PubTator3 scores 0 on CHEBI and GO because its IDs (MeSH chemicals; no GO) don't map into these targets.

## 3. What the reranker gets wrong on GP2 (103 of 1,769)

| Error kind | Count | Example |
|---|---|---|
| Gold in top 10, pick within 3 hops of gold (granularity) | 51 | "EOPD" → *early-onset PD* (gold: *PD*); "phosphorylation" → *protein phosphorylation* (gold: *phosphorylation*) |
| Gold not in top 10 but pick within 3 hops | 14 | "22q11.2DS" → a sibling syndrome; "spastic paraplegia" → *hereditary spastic paraplegia* |
| Gold in top 10, pick unrelated | 33 | "lysine" → *L-lysine zwitterion*; "chromatin" → *chromatin organization* (process instead of component) |
| Gold not in top 10, pick unrelated (true retrieval miss) | 5 | "lysosomal enzyme" → wrong gene; "dystonic dyskinesia" |

Patterns:
- **Disease subtype vs parent.** EOPD, LOPD, familial/autosomal PD and dopa-responsive dystonia
  all have gold *Parkinson disease* or a parent class inherited from MeSH. The reranker's more
  specific choice is arguably **better** than the silver gold. These account for about 70 occurrences.
- **Chemical forms.** CHEBI separates an amino acid class (*lysine*) from *L-lysine* and charged species.
  The gold uses the generic class. The LLM likes the specific stereoisomer or ion, and Valine,
  Magnesium, Calcium and Sodium all fail this way. This is a convention a rule or a trained reranker can learn.
- **GO aspect confusion.** "chromatin" and "chromosome" are cellular components, but the LLM picks the
  *organization* process. The entity type is known (`cellular_component`), so a filter that restricts
  candidates to the right GO aspect would fix these.
- **Complementarity:** the reranker fixes 94 mentions SapBERT gets wrong and breaks 35 SapBERT had right.
  An oracle picking the best of {sieve, sapbert_abbrev, gen_sapbert, llm_rerank} per mention reaches **0.971**.

## 4. How GP2 compares with CRAFT

| Method | GP2 acc@1 | CRAFT acc@1 | CRAFT acc@1-hier | CRAFT r@10 |
|---|---|---|---|---|
| exact | 0.743 | 0.559 | 0.568 | 0.575 |
| sieve | 0.811 | 0.681 | — | 0.699 |
| sapbert | 0.903 | **0.820** | 0.864 | 0.948 |
| sapbert_abbrev | 0.908 | 0.815 | — | 0.950 |
| gen_sapbert | 0.910 | 0.670 | 0.813 | 0.871 |
| llm_rerank | **0.942** | 0.656 | **0.901** | **0.974** |
| pubtator3 | 0.468 | 0.120 | — | 0.121 |
| scilite | 0.506 | 0.139 | — | 0.139 |

The ranking flips on CRAFT because of **annotation conventions**, not because the reranker is
worse at understanding text. CRAFT links "mice" to the genus *Mus* (about 6,600 mentions) and gene names to the
general PR gene class (about 13,400). The reranker picks *Mus musculus* and the mouse-specific protein.
With hierarchy-lenient scoring it is the best method on CRAFT too (0.901). Without PR and NCBITaxon,
the top three methods are tied (0.79–0.80).

**Lesson for GP2:** a gold standard's granularity decides the winner. The same effect, smaller,
shows up in GP2 (EOPD → PD). Before any training, we should decide **our own granularity policy**:
most specific term supported by the text, or the term a curator would pick.

## 5. The potential for GP2

**What is already achievable without training:**
- PubTator3 and SciLite give a usable, correct ID for only about half the mentions on GP2 spans. An
  open-weights pipeline (SapBERT + Qwen3-30B-A3B, one GPU, no API costs) gets **94% strict,
  97–98% lenient**, so most of the missing or wrong IDs in the catalog's GP2 subset can be recovered.
- Gene and organism linking is close to perfect. Diseases (MONDO) are the main gap, at 90%.
- Compute is modest. On GP2 the GPU work itself takes about 5 minutes on one A100 (see [Runtime](#runtime)).
  Most of the wall time went to loading the model weights.

**Cheap improvements, no training needed (expected to add a few points on GP2):**
1. Restrict GO candidates to the aspect the entity type implies (component, process or function).
2. CHEBI convention rule: prefer the generic class over a stereoisomer or charged form unless the text names that form.
3. Route each case by confidence: if exact/sieve finds a dictionary hit, take it (0.99 accurate). Use the reranker only
   for mentions not in the dictionary. This combines the in-dictionary strength of the sieve with the
   reranker's strength elsewhere.
4. Fix the silver gold where it inherited MeSH granularity (EOPD/LOPD/familial PD and similar), so we
   stop counting correct specific picks as errors.

**With training (the earlier proposal):** a fine-tuned cross-encoder reranker over the top 20 SapBERT
candidates. On GP2 its ceiling is r@10 = 0.989, and the current reranker is already at 0.942, so the gain
on GP2 is bounded (about 3–4 points). The bigger expected payoff is cost (minutes instead of an LLM pass),
consistency on conventions, and CRAFT-like corpora. **GP2 should stay evaluation-only:** it's small and its
labels come from an LLM.

## What this does not measure

- **Span detection (NER).** Spans were given. GP2 contains only what SciLite or PubTator3 found.
- **Type disambiguation / acronym collisions: the GP2 issue itself.** The LLM review flagged
  "GP2" tagged as a gene **906 times** (PubTator3 675 `wrong_type` + 18 `not_entity`; SciLite 231
  `wrong_type`). Those items have no gold ID, so they are rejected from the linking task. The
  `resource_collision` stratum is empty in this test. Testing this needs a separate experiment where
  the system must **refuse to link** or **re-type** a span. The adjudication rules and
  `audit-collisions` cover it today.
- **Silver-gold quality.** GP2 labels come from an LLM review, not experts. Disagreements found
  above (granularity) suggest a small expert check of the MONDO and CHEBI items before trusting
  differences under about 2 points.
- **Variants, accessions, cell lines.** These types have no target ontology in this test (670 variant items
  were excluded).

## 6. Extended test: linking on spans the tools never found (`gp2_full`, 2026-11-25)

The GP2 test above only contains spans SciLite or PubTator3 proposed. The recall gold set
(`reports/gp2_ner_recall.md`) adds entities found by blind Claude annotation and confirmed by a skeptical verifier.
`gp2_full` is every gold item with an ID in a target ontology:
- **2,631 mentions**, of which 1,592 are reused unchanged from the old task.
- **Strata:** `tool_found` (1,845) means a tool tagged the string with that type, allowing boundary differences. `tool_missed` (786) means neither tool did.
- **Rejected (730):** gold items with no usable ID. These are blind-found symptoms with no MONDO term (223), and tool IDs with no
  CHEBI or MONDO mapping (507, the same kind the old task rejected). Rejections are in `data/linking/tasks/rejected_gp2_full.tsv`.

**acc@1 by stratum**

| Method | all (2,631) | tool_found (1,845) | **tool_missed (786)** | not in dictionary (897) |
|---|---|---|---|---|
| exact (SchemaLink-like) | 0.652 | 0.719 | 0.492 | 0.000 |
| sieve | 0.712 | 0.788 | 0.534 | 0.177 |
| sapbert | 0.843 | 0.875 | 0.770 | 0.618 |
| sapbert_abbrev | 0.859 | 0.879 | 0.810 | 0.668 |
| gen_sieve | 0.792 | 0.837 | 0.688 | 0.479 |
| gen_sapbert | 0.851 | 0.875 | 0.795 | 0.668 |
| **llm_rerank** | **0.907** | **0.918** | **0.883** | **0.787** |
| pubtator3 | 0.271 | 0.386 | 0.000 | 0.159 |
| scilite | 0.324 | 0.461 | 0.000 | 0.136 |

r@10 for llm_rerank: 0.971 overall and 0.958 on `tool_missed`. Hierarchy-lenient acc@1: 0.963 overall, 0.943 on `tool_missed`.

**`tool_missed` by ontology (acc@1)**

| Target | n | exact | sieve | sapbert_abbrev | gen_sapbert | llm_rerank |
|---|---|---|---|---|---|---|
| HGNC | 245 | 0.894 | 0.906 | 0.980 | 0.967 | 0.976 |
| MONDO | 269 | 0.182 | 0.242 | 0.718 | 0.677 | 0.822 |
| GO | 186 | 0.333 | 0.403 | 0.753 | 0.720 | 0.839 |
| CHEBI | 76 | 0.710 | 0.724 | 0.776 | 0.816 | 0.895 |
| NCBITaxon | 10 | 0.300 | 0.300 | 0.500 | 1.000 | 1.000 |

What this shows:
- **The pipeline works on mentions the tools never see.** The reranker links 88% of `tool_missed` mentions
  correctly, against 92% where a tool also found the span. Because the tools produced nothing for these spans,
  their score is zero by construction. A pipeline that only re-links the tools' spans would never reach these 786 mentions.
- **These spans are harder:** half of them aren't dictionary names, against 25% in the old task. Exact match drops to 0.49 and the sieve to 0.53.
  Dictionary methods are not enough here. Their failures are concentrated in MONDO (0.18 / 0.24) and GO (0.33 / 0.40):
  disease subtypes and phenotypes ("SNCA-PD", "atypical parkinsonism", "cognitive dysfunction") and free-form processes
  ("endosomal trafficking", "dopamine uptake").
- **The ranking of methods is the same as before:** llm_rerank > sapbert_abbrev ≈ gen_sapbert > sieve > exact.
- **The remaining errors look like the old ones.** Of the 92 reranker errors on `tool_missed`, 59 have the gold among the top 10 candidates and 47 pick a term within 3 hierarchy steps of the gold.
  Typical cases are granularity again: "monogenic PD", "PARK-RAB32" and "familial PD" have gold *Parkinson disease*, and the reranker picks a
  subtype. There are also GO near-misses ("transcription" → *regulation of transcription*).
- **The overall drop** from the old task (0.942 → 0.907) comes mostly from the new, harder mentions. Within `tool_found` the reranker is at 0.918.
  New `tool_found` rows have IDs chosen by the blind annotators and verifiers, not by the tools.

Caveats specific to `gp2_full`:
- Gold IDs of blind-found items come from Claude agents that searched the same name tables the linkers use. That favours dictionary-findable
  terms, so it would flatter exact and sieve if anything, yet they still score lowest.
- The rerank model (Qwen3) differs from the gold annotators (Claude), so the LLM-vs-LLM bias is limited, but it isn't zero.
- Source predictions are matched by exact string. A tool that tagged an overlapping string (for example "PD" inside "early-onset PD") gets no credit,
  so the pubtator3 and scilite rows understate the tools on `tool_found`.

## 7. BioLORD-2023 and CODER++ instead of SapBERT (2026-11-29)

BioLORD-2023 (`FremyCompany/BioLORD-2023`; Remy et al., JAMIA 2024) is trained on concept definitions as well as
names, and is reported to beat SapBERT on concept similarity. We ran it as a drop-in for SapBERT's
nearest-neighbour search: same ontology names, same queries, top 20, mean pooling, 128 tokens
(`configs/linking/biolord.yaml`, `deploy/k8s/submit.sh biolord`; one A100, about 20 min for both corpora).

| | CRAFT test acc@1 | CRAFT test r@10 | gp2_full acc@1 | gp2_full r@10 | gp2_full tool_missed acc@1 |
|---|---|---|---|---|---|
| SapBERT (span) | **0.804** | 0.935 | **0.843** | **0.945** | **0.770** |
| SapBERT + long form | **0.808** | **0.939** | **0.859** | **0.960** | **0.810** |
| BioLORD (span) | 0.761 | 0.891 | 0.781 | 0.886 | 0.636 |
| BioLORD + long form | 0.755 | 0.903 | 0.790 | 0.897 | 0.669 |

All corpus, all strata (r@10): CRAFT SapBERT 0.948 vs BioLORD 0.903.

**Per ontology (with long form), acc@1 for SapBERT vs BioLORD:**
- **CRAFT test:**
  - BioLORD ties on NCBITaxon (0.93), SO (0.88) and UBERON (0.82 vs 0.82).
  - It loses on GO (0.54 vs 0.76), PR (0.79 vs 0.85) and CL (0.75 vs 0.79).
- **gp2_full:** it loses everywhere, most on MONDO (0.65 vs 0.78) and GO (0.76 vs 0.83).

**Conclusion: SapBERT stays as the candidate generator.** BioLORD's training favours clinical concept similarity
(related concepts end up close together), which hurts exact name matching for gene, protein, GO and disease
names. Its licence ("other": IHTSDO and NLM/UMLS terms) would also need clearing for use in the CARD Catalog.
Predictions: `data/linking/predictions/<corpus>/{biolord,biolord_abbrev,gen_biolord}.tsv`.

**CODER++ (2026-11-29).** `GanjinZero/coder_eng_pp` (Zeng, Yuan & Yu 2022; Apache-2.0) adds UMLS knowledge-graph
relations and hard negatives to SapBERT-style synonym training. Same drop-in run (`configs/linking/coder.yaml`,
[CLS] pooling, 32 tokens):

| | CRAFT test acc@1 | CRAFT test r@10 | gp2_full acc@1 | gp2_full r@10 | gp2_full tool_missed acc@1 |
|---|---|---|---|---|---|
| SapBERT + long form | **0.808** | **0.939** | **0.859** | **0.960** | **0.810** |
| CODER++ (span) | 0.730 | 0.895 | 0.778 | 0.870 | 0.655 |
| CODER++ + long form | 0.730 | 0.906 | 0.788 | 0.878 | 0.682 |

**Per ontology, CODER++ vs SapBERT (with long form):**
- It ties on CHEBI and NCBITaxon.
- It loses everywhere else, most on CL (CRAFT 0.51 vs 0.79), GO (0.54 vs 0.76) and MONDO (gp2_full 0.62 vs 0.78).

**Both relation-trained encoders (BioLORD, CODER++) lose to SapBERT by 5–8 points at rank 1.** Pulling related
concepts together blurs the exact distinctions linking needs, so relations belong in the reranker's input or as
hard negatives, not in the embedding space.

## Runtime

Sources: k8s job status and pod logs for the GPU stages (2026-11-23); `time` output from the
previous session for the local steps; exact/sieve re-timed on 2026-11-25 (outputs identical).

**Local CPU steps (MacBook):**

| Step | GP2 | CRAFT | Notes |
|---|---|---|---|
| `ontologies` (build dictionaries) | — | — | 6 s (SO, CL, UBERON, GO, MONDO, HGNC), 11 s (PR), 51 s (CHEBI + NCBITaxon); downloads may have been cached |
| `link-task` | 5.6 s for both | | |
| `link --method exact` | 16 s | 19 s | mostly loading the dictionaries |
| `link --method sieve` | 2.4 min | 2.6 min | mostly building indexes (NCBITaxon has 3.5M names) |
| `link --method sources` | not timed | not timed | |
| `link-score` | 56 s for both, all 9 methods | | |

**GPU stages: one job each, 1× NVIDIA A100 80GB PCIe, Qwen3-30B-A3B via vLLM 0.29:**

| Stage | Job wall time | Loading the model | GP2 inference | CRAFT inference |
|---|---|---|---|---|
| `gen` (LLM writes the standard name) | 42 min | **24.4 min** weights + 1 min engine init | **12 s** (1,750 prompts) | 12.9 min (105,553 prompts) |
| `sapbert` (embed ontologies + kNN) | 11 min | about 1 min | **3.2 min** | 6.8 min |
| `rerank` (LLM picks among ≤20) | 95 min | **24.6 min** weights + 1 min engine init | **61 s** (1,750 prompts) | 66.4 min (105,559 prompts) |

What these numbers mean:
- **For GP2, the actual compute is about 5 minutes.** Of the 2.5 h of GPU job time, about 50 minutes
  went to loading the 57 GB of Qwen weights twice from the shared volume (~39 MB/s), and most of
  the rest was CRAFT.
- **Easy speedups:**
  - Copy the weights to node-local disk, or run `gen` and `rerank` in one job so the model loads once.
  - Cache the SapBERT ontology embeddings, which are currently recomputed for each corpus. NCBITaxon
    alone (3.56M names) takes 2–2.7 min each time.
- **Throughput:** generation runs at about 140 prompts/s and reranking at about 26 prompts/s, because rerank prompts
  carry 20 candidates. At that rate, reranking all ~10k GP2 mention occurrences without deduplication would take about 6 min.
- **`gp2_full` rerun (2026-11-25, 2,631 mentions, same A100):**
  - `gen`: 28 min, of which 25.6 min was weight loading.
  - `sapbert`: 5 min.
  - `rerank`: 30 min, of which 25.3 min was weight loading.
  - Total: 64 min for about 2 min of actual inference. The CPU linkers took 2.5 min.
- **Not included:** the GP2 review that produced the silver gold (Claude agents, 2026-11-19), which
  ran once and isn't part of the linking pipeline.

## Reproduce

```bash
annotagent ontologies                      # data/linking/ontologies/<PREFIX>/
annotagent link-task                       # data/linking/tasks/{craft,gp2}.tsv (+ rejected_*.tsv)
for c in craft gp2; do for m in exact sieve sources; do
  annotagent link --corpus $c --method $m  # sources = pubtator3 + scilite IDs
done; done
# GPU stages, in order (k8s: deploy/k8s/job-linking.yaml):
annotagent link-gpu --config configs/linking/gen.yaml
annotagent link-gpu --config configs/linking/sapbert.yaml
annotagent link-gpu --config configs/linking/rerank.yaml
annotagent link-score                      # data/linking/scores/linking_scores.tsv + outcomes_*.tsv
```

Per-mention outcomes for every method: `data/linking/scores/gp2/outcomes_<method>.tsv`.
