// Blind (unseeded) annotation of GP2 full-text chunks: step 1 of annotagent.eval.blind.
// Run with the Claude Code Workflow tool after `annotagent blind-prep`. args:
//   {base: "<data>/review/gp2", onto: "<data>/linking/ontologies", scratch: "<writable tmp dir>",
//    items: [{p: paper_id, k: chunk, n: n_chunks}, ...]}   (blind/workitems.json, keys renamed)
// Then: `annotagent blind-candidates`.
export const meta = {
  name: 'gp2-blind-annotation',
  description: 'Blind (unseeded) entity annotation of GP2 full-text chunks',
  phases: [{ title: 'Annotate', detail: 'one agent per text chunk, no tool annotations shown' }],
}

const BASE = args.base
const ONTO = args.onto
const SCRATCH = args.scratch
const ITEMS = args.items

const GUIDE = `
Entity types (use exactly these):
- gene_protein: genes and gene products (symbols and names), e.g. LRRK2, "glucocerebrosidase", GBA1, alpha-synuclein.
- variant: sequence variants and genotypes: rsIDs, HGVS (p.G2019S, c.1226A>G), named alleles (E326K, APOE e4), CNVs/repeat expansions when named.
- resource: datasets, cohorts, consortia, programs, biobanks, data platforms, databases, software/tools with a name (GP2, AMP-PD, UK Biobank, PPMI, gnomAD, ClinVar, PLINK).
- cell_model: named cell lines or iPSC lines (HEK293, SH-SY5Y).
- disease: diseases, syndromes, disorders, and named clinical phenotypes/symptoms (Parkinson's disease, EOPD, dementia, REM sleep behaviour disorder, dyskinesia).
- chemical: drugs, metabolites, small molecules, elements, reagents (levodopa, dopamine, ambroxol, calcium).
- organism: species/taxa (human, Homo sapiens, mice, E. coli, zebrafish). Do NOT annotate "patients", "participants", "individuals", "cases", "controls".
- biological_process, cellular_component, molecular_function: GO-style concepts when used as such (autophagy, lysosome, mitochondria, kinase activity).

Rules:
- Annotate EVERY distinct mention in the chunk, including those in tables, figure legends, supplementary text, acknowledgements and data-availability sections. Do not skip "obvious" or repeated entities.
- Each row is one distinct (span_text, entity_type) in this chunk. span_text is the exact surface string as it appears (keep case and punctuation). Different surface forms are separate rows ("PD", "Parkinson's disease", "Parkinson disease" -> 3 rows). n_occurrences = how many times that exact string occurs in the chunk with that meaning.
- Use the longest complete mention ("early-onset Parkinson's disease", not "Parkinson's disease" inside it). Also add the nested short form as its own row only if it also occurs on its own.
- Abbreviations: annotate both the long form and the abbreviation as separate rows (e.g. "Global Parkinson's Genetics Program" and "GP2", both resource).
- Judge type by meaning IN THIS PAPER: "GP2" here is the Global Parkinson's Genetics Program (resource), not a gene; check definitions anywhere in the paper.
- Not entities: generic words (gene, protein, variant, disease, cohort, patients), statistics, methods/assays (GWAS, PCR, sequencing), author names, institutions, funders, countries, journal names.

Identifiers (normalized_id) — look them up, never invent:
- Name tables: ${ONTO}/<PREFIX>/names.tsv with columns curie, name, scope; term labels in ${ONTO}/<PREFIX>/terms.tsv.
  gene_protein -> HGNC, disease -> MONDO, chemical -> CHEBI, organism -> NCBITaxon, GO types -> GO.
  Example: grep -i -P "\\tparkinson disease\\t" ${ONTO}/MONDO/names.tsv   (also try the long form, singular, or without the possessive 's).
- Pick the term that best matches the meaning in context (most specific supported by the text). If no good term is found, leave "".
- variant: the rsID if given (rs34637584) else "GENE:p.X" / "GENE:c.X" from the text. resource: "resource:<ACRONYM or short name>". cell_model: "" unless you are sure of the Cellosaurus CVCL_ id.`

const prompt = (w) => `You are annotating biomedical named entities in one paper of the GP2 (Global Parkinson's Genetics Program) corpus. This is a recall-oriented gold standard: we want EVERY entity mention, found by you alone (no automatic annotations are given).

Text to annotate (chunk ${w.k + 1} of ${w.n} of paper ${w.p}; sections start with "## "): ${BASE}/blind/chunks/${w.p}.part${w.k}.txt
Full paper text, for abbreviation definitions and context only (annotate only the chunk above): ${BASE}/texts/${w.p}.txt
${GUIDE}

Procedure:
1. Read the whole chunk. Grep the full text for definitions of any abbreviation you are unsure about.
2. Go section by section and build the list of distinct (span_text, entity_type) rows with counts and one example context (<= 30 words, copied from the text).
3. Second sweep: re-read the chunk from the top specifically looking for anything you missed (tables, legends, gene lists, drug names, organisms, resources). Add them.
4. Look up identifiers as described.

Write the result with the Write tool as JSON to exactly: ${BASE}/blind/annotations/${w.p}.part${w.k}.json
Format: {"paper_id": "${w.p}", "chunk": ${w.k}, "entities": [{"span_text": "...", "entity_type": "...", "normalized_id": "...", "n_occurrences": 1, "example_context": "..."}]}
Do not create or modify any other file. If you need helper scripts or drafts, put them ONLY in ${SCRATCH}/blind_${w.p}_${w.k}/ (other agents run in parallel and share the scratchpad). Then return the counts.`

const SUMMARY = {
  type: 'object',
  properties: {
    paper_id: { type: 'string' },
    chunk: { type: 'integer' },
    n_entities: { type: 'integer' },
    n_with_id: { type: 'integer' },
    notes: { type: 'string' },
  },
  required: ['paper_id', 'chunk', 'n_entities', 'n_with_id'],
}

phase('Annotate')
const res = await parallel(ITEMS.map((w) => () =>
  agent(prompt(w), { label: `annotate ${w.p}#${w.k}`, phase: 'Annotate', schema: SUMMARY })))
return { done: res.filter(Boolean), failed: ITEMS.filter((w, i) => !res[i]).map((w) => `${w.p}#${w.k}`) }
