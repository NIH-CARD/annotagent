// Skeptical verification of blind-annotation candidates: step 2 of annotagent.eval.blind.
// Run with the Claude Code Workflow tool after `annotagent blind-candidates`. args:
//   {base: "<data>/review/gp2", onto: "<data>/linking/ontologies", scratch: "<writable tmp dir>",
//    items: <contents of blind/verify_workitems.json>}
// Then: `annotagent blind-score`.
export const meta = {
  name: 'gp2-blind-verify',
  description: 'Skeptically verify blind-annotation entities that SciLite/PubTator3 did not produce (GP2 recall gold)',
  phases: [{ title: 'Verify', detail: 'one agent per paper chunk of candidate misses' }],
}

const BASE = args.base
const ONTO = args.onto
const SCRATCH = args.scratch
const ITEMS = args.items

const CRITERIA = `
Entity types: gene_protein, variant, resource, cell_model, disease, chemical, organism, biological_process, cellular_component, molecular_function.
- resource = a NAMED dataset, cohort, study, consortium, program, biobank, database, data platform, genotyping array/platform, or software tool (GP2, AMP-PD, PPMI, UK Biobank, gnomAD, PLINK, NeuroBooster Array). Their long forms and URLs naming them count too.
- NOT entities (verdict wrong, issue not_entity): funders/funding bodies acting only as funders (e.g. "funded by the Michael J. Fox Foundation"), universities, institutes, companies as companies, countries, journals, people, clinical rating scales and questionnaires (MDS-UPDRS, MoCA), statistical methods, assays/techniques (GWAS, PCR, WGS), generic words (gene, protein, disease, variant, cohort, patients).
- disease includes named clinical phenotypes/symptoms; organism excludes "patients/participants".

For each candidate decide:
- verdict: ok (really an entity of that type in THIS paper's context, span boundaries sensible), suspicious (debatable type/boundary/too generic), wrong (not an entity, or clearly a different type).
- issue: none | not_entity | wrong_type | boundary | too_generic | wrong_id | other.
- final_type: the correct type ("none" if not an entity).
- final_id: the correct identifier. Check the proposed normalized_id: for HGNC/MONDO/CHEBI/NCBITaxon/GO look it up in ${ONTO}/<PREFIX>/terms.tsv (curie, label, definition, parents) and search names in ${ONTO}/<PREFIX>/names.tsv (curie, name, scope), e.g. grep -i -P "\\tdopa-responsive dystonia\\t" ${ONTO}/MONDO/names.tsv. Keep it if right, replace it if a better term exists (most specific supported by the text), "" if none. variant: rsID or GENE:p./c. notation; resource: resource:<name>. Never invent IDs.
- reason: <= 20 words citing the text.`

const prompt = (w) => `You are a skeptical verifier for a recall-oriented gold standard of biomedical entities in paper ${w.p} of the GP2 (Global Parkinson's Genetics Program) corpus.

A first annotator read the paper and proposed entities. The ones below were NOT produced (with this type) by the automatic taggers SciLite/PubTator3, so they are candidate misses of those tools. Your job is to confirm or reject each one, trying to REFUTE it: is it really an entity of that type here?

Candidates (TSV, ${w.n} rows): ${BASE}/blind/verify_items/${w.p}.part${w.k}.tsv
Columns: cand_id, span_text, entity_type, normalized_id, n_occurrences, example_context, tool_items.
tool_items, if non-empty, lists what the automatic tools said about the same string ("source:type->verdict/issue" from an earlier review of THOSE tool annotations, which may have had a different type or ID). It is context only; judge the candidate yourself.
Full paper text (sections start with "## "): ${BASE}/texts/${w.p}.txt  — grep it for every span you are unsure about and for abbreviation definitions.
${CRITERIA}

Judge EVERY row. Write JSON with the Write tool to exactly: ${BASE}/blind/verify/${w.p}.part${w.k}.json
Format: {"paper_id": "${w.p}", "chunk": ${w.k}, "checks": [{"cand_id": "...", "verdict": "ok|suspicious|wrong", "issue": "...", "final_type": "...", "final_id": "...", "reason": "..."}]}
Exactly ${w.n} checks, one per cand_id. Do not create or modify any other file; if you need helper scripts or drafts put them ONLY in ${SCRATCH}/verify_${w.p}_${w.k}/ (other agents run in parallel). Then return the counts.`

const SUMMARY = {
  type: 'object',
  properties: {
    paper_id: { type: 'string' }, chunk: { type: 'integer' }, n_written: { type: 'integer' },
    ok: { type: 'integer' }, suspicious: { type: 'integer' }, wrong: { type: 'integer' },
    id_changed: { type: 'integer' }, notes: { type: 'string' },
  },
  required: ['paper_id', 'chunk', 'n_written', 'ok', 'suspicious', 'wrong'],
}

phase('Verify')
log(`${ITEMS.length} chunks, ${ITEMS.reduce((a, w) => a + w.n, 0)} candidates`)
const res = await parallel(ITEMS.map((w) => () =>
  agent(prompt(w), { label: `verify ${w.p}#${w.k}`, phase: 'Verify', schema: SUMMARY })))
const done = res.filter(Boolean)
const tot = (k) => done.reduce((a, r) => a + (r[k] || 0), 0)
return {
  chunks_done: done.length,
  failed: ITEMS.filter((w, i) => !res[i]).map((w) => `${w.p}#${w.k}`),
  count_mismatch: done.filter((r, i) => r.n_written !== ITEMS.find((w) => w.p === r.paper_id && w.k === r.chunk)?.n).map((r) => `${r.paper_id}#${r.chunk}`),
  ok: tot('ok'), suspicious: tot('suspicious'), wrong: tot('wrong'), id_changed: tot('id_changed'),
}
