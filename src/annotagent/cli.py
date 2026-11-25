"""Command-line entry point: `annotagent <command>`.

Corpus files live under `<data>/corpus/<name>/` with fixed names, so commands
chain without path plumbing:
  manifest.tsv, scilite.tsv, pubtator3.tsv, adjudicated_<source>.tsv,
  labelling_sheet_<source>.tsv, gold.tsv (CRAFT), scores/, rejected_*.tsv,
  suppressed_*.tsv, scores/unaligned_*.tsv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from annotagent import corpus as corpus_mod
from annotagent.adapters import craft, europepmc, pubtator, scilite
from annotagent.audit.acronym_collisions import find_collisions
from annotagent.eval import align, blind, gold, sampler, score
from annotagent.io import read_tsv, write_rejected, write_tsv
from annotagent.paths import (
    PROJECT_ROOT, catalog_dir, catalog_inventory, catalog_misc_publications, catalog_scilite, data_dir,
)
from annotagent.linking import lexical, sources as link_sources, tasks as link_tasks
from annotagent.linking import score as link_score
from annotagent.resources import hgnc, mappings, ontology
from annotagent.resources.inventory import load_resource_acronyms
from annotagent.rules.abbreviations import adjudicate
from annotagent.schema import json_schema_text

logger = logging.getLogger(__name__)


def _corpus_dir(name: str) -> Path:
    return data_dir() / "corpus" / name.lower()


def _resources(args) -> dict[str, str]:
    return load_resource_acronyms(catalog_inventory(catalog_dir(args.catalog_dir)))


def _hgnc_index(refresh: bool = False):
    return hgnc.build_index(hgnc.load(hgnc.download(refresh=refresh)))


def cmd_schema(args) -> None:
    """Write the contract JSON schema."""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json_schema_text())
    logger.info("Wrote JSON schema to %s", out)


def cmd_corpus(args) -> None:
    """Build the paper manifest for a resource."""
    manifest = corpus_mod.build_manifest(catalog_misc_publications(catalog_dir(args.catalog_dir)), args.resource)
    write_tsv(manifest, _corpus_dir(args.resource) / "manifest.tsv")


def cmd_scilite(args) -> None:
    """Convert SciLite annotations for the corpus papers (all entity types)."""
    cdir = _corpus_dir(args.corpus)
    manifest = read_tsv(cdir / "manifest.tsv")
    path = catalog_scilite(catalog_dir(args.catalog_dir))
    raw = scilite.load(path, paper_ids=set(manifest["pmcid"]) - {""})
    valid, rejected = scilite.to_contract(raw, source_version=path.stem)
    write_tsv(valid, cdir / "scilite.tsv")
    write_rejected(rejected, cdir / "rejected_scilite.tsv")
    logger.info("SciLite entity types: %s", valid["entity_type"].value_counts().to_dict())


def cmd_pubtator(args) -> None:
    """Fetch PubTator3 annotations for the corpus papers and convert them."""
    cdir = _corpus_dir(args.corpus)
    manifest = read_tsv(cdir / "manifest.tsv")
    docs = pubtator.PubTatorClient().fetch(manifest["pmid"], full=not args.abstract_only)
    valid, rejected = pubtator.to_contract(docs.values())
    write_tsv(valid, cdir / "pubtator3.tsv")
    write_rejected(rejected, cdir / "rejected_pubtator3.tsv")


def cmd_craft(args) -> None:
    """Build the CRAFT corpus: manifest (with text paths) and gold annotations."""
    root = craft.craft_dir(args.craft_dir)
    cdir = _corpus_dir("craft")
    write_tsv(craft.manifest(root), cdir / "manifest.tsv")
    valid, rejected = craft.load(root)
    write_tsv(valid, cdir / "gold.tsv")
    write_rejected(rejected, cdir / "rejected_gold.tsv")


def cmd_europepmc(args) -> None:
    """Fetch SciLite annotations from the Europe PMC API for the corpus papers."""
    cdir = _corpus_dir(args.corpus)
    manifest = read_tsv(cdir / "manifest.tsv")
    valid, rejected = europepmc.to_contract(europepmc.EuropePMCClient().fetch(manifest["pmcid"]))
    write_tsv(valid, cdir / "scilite.tsv")
    write_rejected(rejected, cdir / "rejected_scilite.tsv")
    logger.info("SciLite entity types: %s", valid["entity_type"].value_counts().to_dict())


def cmd_score_gold(args) -> None:
    """Score sources against a gold file with offsets, per ontology (mention and concept level)."""
    cdir = _corpus_dir(args.corpus)
    manifest = read_tsv(cdir / "manifest.tsv")
    if "text_path" not in manifest.columns:
        raise ValueError(f"{cdir / 'manifest.tsv'} has no text_path column; score-gold needs reference texts")
    texts = {p: Path(t).read_text(encoding="utf-8") for p, t in zip(manifest["paper_id"], manifest["text_path"])}
    gold_df = read_tsv(cdir / args.gold)
    xwalk = mappings.build_crosswalk(hgnc.load(hgnc.download()), refresh=args.refresh_mappings)
    tables = []
    for name in args.compare:
        preds = read_tsv(cdir / f"{name}.tsv")
        aligned, unaligned = align.align(preds, texts)
        write_tsv(unaligned, cdir / "scores" / f"unaligned_{name}.tsv")
        table = gold.score_source(gold_df, aligned, xwalk, papers=set(preds["paper_id"]))
        table.insert(0, "source", name)
        table.insert(3, "pred_rows", len(preds))
        table.insert(4, "aligned_rows", len(aligned))
        tables.append(table)
    out = pd.concat(tables, ignore_index=True)
    write_tsv(out.round(4), cdir / "scores" / "gold_scores.tsv")


def _linking_dir() -> Path:
    return data_dir() / "linking"


ALL_TARGETS = list(ontology.OBO_ONTOLOGIES) + ["HGNC"]


def _redirects() -> dict[str, dict[str, str]]:
    out = {}
    for prefix in ALL_TARGETS:
        path = ontology.ontology_dir(prefix) / "redirect.tsv"
        if path.exists():
            red = read_tsv(path)
            out[prefix] = dict(zip(red["old"], red["new"]))
    return out


def _paper_texts(corpus: str) -> dict[str, str]:
    """Full texts by paper_id: CRAFT from its text files, gp2_full from the review texts, others from PubTator3."""
    if corpus == "gp2_full":  # every GP2 paper, incl. those PubTator3 has no full text for
        return {p.stem: p.read_text(encoding="utf-8") for p in sorted((data_dir() / "review" / "gp2" / "texts").glob("*.txt"))}
    manifest = read_tsv(_corpus_dir(corpus) / "manifest.tsv")
    if "text_path" in manifest.columns:
        return {p: Path(t).read_text(encoding="utf-8") for p, t in zip(manifest["paper_id"], manifest["text_path"])}
    docs = pubtator.PubTatorClient().fetch(manifest["pmid"], full=True)
    return {pubtator.doc_pmcid(d) or pubtator.doc_pmid(d): pubtator.document_text(d) for d in docs.values()}


def cmd_ontologies(args) -> None:
    """Download target ontologies and build their name dictionaries."""
    for prefix in args.prefixes:
        if prefix == "HGNC":
            path = hgnc.download()
            meta = path.with_suffix(".meta.json")
            version = meta.read_text().split('"retrieved_at": "')[1].split('"')[0] if meta.exists() else ""
            ontology.build_hgnc(hgnc.load(path), version=f"hgnc_complete_set {version}")
        else:
            ontology.build_from_obo(prefix, ontology.download_obo(ontology.OBO_ONTOLOGIES[prefix]))


def cmd_link_task(args) -> None:
    """Build the linking tasks (gold spans + gold IDs) for CRAFT and GP2."""
    out = _linking_dir() / "tasks"
    redirects = _redirects()
    cdir = _corpus_dir("craft")
    craft_task = link_tasks.craft_task(read_tsv(cdir / "gold.tsv"), read_tsv(cdir / "manifest.tsv"), redirects)
    no_dict = ~craft_task["target"].isin(ALL_TARGETS)
    write_rejected(craft_task[no_dict].assign(_validation_errors="no dictionary for target ontology"),
                   out / "rejected_craft.tsv")
    write_tsv(link_tasks.add_long_forms(craft_task[~no_dict], _paper_texts("craft")), out / "craft.tsv")
    hgnc_df = hgnc.load(hgnc.download())
    collisions = read_tsv(data_dir() / "audit" / "acronym_collisions.tsv")
    task, rejected = link_tasks.gp2_task(
        read_tsv(data_dir() / "review" / "gp2" / "annotation_review.tsv"), link_tasks.GeneMapper(hgnc_df),
        mappings.build_crosswalk(hgnc_df), redirects, set(collisions["abbreviation"].str.upper()),
    )
    write_tsv(link_tasks.add_long_forms(task, _paper_texts("gp2")), out / "gp2.tsv")
    write_rejected(rejected, out / "rejected_gp2.tsv")
    gold_path = _blind_dir() / "gold_recall.tsv"
    if not gold_path.exists():
        logger.warning("No %s; skipping the gp2_full task (run blind-score first)", gold_path)
        return
    items = read_tsv(_blind_dir() / "blind_annotations.tsv")
    contexts = dict(zip(zip(items["paper_id"], items["span_norm"]), items["example_context"]))
    gold_df = read_tsv(gold_path)
    term_ids = {t: set(ontology.load(t).terms["curie"]) for t in sorted(set(link_tasks.TARGETS.values()))}
    full, rejected_full = link_tasks.gp2_full_task(task, gold_df, contexts, term_ids, redirects)
    write_tsv(link_tasks.add_long_forms(full, _paper_texts("gp2_full")), out / "gp2_full.tsv")
    write_rejected(rejected_full, out / "rejected_gp2_full.tsv")


def cmd_link(args) -> None:
    """Run a CPU linker (exact, sieve, sources) on a linking task."""
    task = read_tsv(_linking_dir() / "tasks" / f"{args.corpus}.tsv")
    out = _linking_dir() / "predictions" / args.corpus
    if args.method == "sources":
        hgnc_df = hgnc.load(hgnc.download())
        xwalk = mappings.build_crosswalk(hgnc_df)
        if args.corpus == "craft":
            cdir = _corpus_dir("craft")
            gold_df, texts = read_tsv(cdir / "gold.tsv"), _paper_texts("craft")
            for name in ("pubtator3", "scilite"):
                aligned, _ = align.align(read_tsv(cdir / f"{name}.tsv"), texts)
                write_tsv(link_sources.craft_predictions(gold_df, aligned, xwalk, name), out / f"{name}.tsv")
        else:
            review = read_tsv(data_dir() / "review" / "gp2" / "annotation_review.tsv")
            genes, redirects = link_tasks.GeneMapper(hgnc_df), _redirects()
            for name in ("pubtator3", "scilite"):
                write_tsv(link_sources.gp2_predictions(review, name, genes, xwalk, redirects), out / f"{name}.tsv")
        return
    indexes = {t: lexical.NameIndex(ontology.load(t)) for t in sorted(set(task["target"]))}
    if args.method == "exact":
        preds = lexical.link_exact(task, indexes)
    else:
        preds = lexical.link_sieve(task, indexes, _paper_texts(args.corpus))
    write_tsv(preds, out / f"{args.method}.tsv")


def cmd_link_score(args) -> None:
    """Score every predictions file found for the linking tasks."""
    tables = []
    for corpus in args.corpora:
        task = read_tsv(_linking_dir() / "tasks" / f"{corpus}.tsv")
        ontos = {t: ontology.load(t) for t in sorted(set(task["target"]))}
        task["lexical"] = link_score.lexical_stratum(task, ontos)
        outcomes = {}
        for path in sorted((_linking_dir() / "predictions" / corpus).glob("*.tsv")):
            outcomes[path.stem] = link_score.mention_outcomes(task, read_tsv(path), ontos)
            write_tsv(outcomes[path.stem], _linking_dir() / "scores" / corpus / f"outcomes_{path.stem}.tsv")
        if outcomes:
            tables.append(link_score.summarize(outcomes))
    write_tsv(pd.concat(tables, ignore_index=True), _linking_dir() / "scores" / "linking_scores.tsv")


def cmd_link_gpu(args) -> None:
    """Run a GPU linking stage (gen, sapbert, rerank) from a YAML config."""
    import yaml

    from annotagent.linking import stages

    config = yaml.safe_load(Path(args.config).read_text())
    if args.corpora:
        config["corpora"] = args.corpora
    logger.info("Linking stage config: %s", config)
    stages.run(config)


def cmd_adjudicate(args) -> None:
    """Run the baseline adjudicator over one source's corpus annotations."""
    cdir = _corpus_dir(args.corpus)
    ann = read_tsv(cdir / f"{args.source}.tsv")
    texts = None
    if args.with_text:
        manifest = read_tsv(cdir / "manifest.tsv")
        docs = pubtator.PubTatorClient().fetch(manifest["pmid"], full=True)
        texts = {pubtator.doc_pmcid(d) or pubtator.doc_pmid(d): pubtator.document_text(d) for d in docs.values()}
    kept, suppressed = adjudicate(ann, _resources(args), texts)
    write_tsv(kept, cdir / f"adjudicated_{args.source}.tsv")
    write_tsv(suppressed, cdir / f"suppressed_{args.source}.tsv")


def cmd_sample(args) -> None:
    """Build a labelling sheet from one source's corpus annotations."""
    cdir = _corpus_dir(args.corpus)
    out = cdir / f"labelling_sheet_{args.source}.tsv"
    if out.exists() and not args.force:
        logger.error("%s exists and may contain labels; pass --force to overwrite", out)
        sys.exit(1)
    sheet = sampler.build_sheet(
        read_tsv(cdir / f"{args.source}.tsv"), _resources(args), _hgnc_index(),
        entity_types=tuple(args.types.split(",")), n=args.n, seed=args.seed, collapse=not args.no_collapse,
    )
    write_tsv(sheet, out)


def cmd_score(args) -> None:
    """Score a labelled sheet, optionally comparing other sources on the same items."""
    cdir = _corpus_dir(args.corpus)
    labelled, rejected, _ = score.validate_labels(read_tsv(Path(args.sheet)))
    write_rejected(rejected, cdir / "scores" / "rejected_labels.tsv")
    if labelled.empty:
        logger.warning("No labelled rows in %s; nothing to score", args.sheet)
        return
    write_tsv(score.precision_table(labelled), cdir / "scores" / "precision.tsv")
    if args.compare:
        others = {name: read_tsv(cdir / f"{name}.tsv") for name in args.compare}
        write_tsv(score.compare(labelled, others), cdir / "scores" / "compare.tsv")


def cmd_audit_collisions(args) -> None:
    """Cross resource acronyms with HGNC and report collisions."""
    catalog = catalog_dir(args.catalog_dir)
    df = find_collisions(
        load_resource_acronyms(catalog_inventory(catalog)),
        _hgnc_index(refresh=args.refresh_hgnc),
        None if args.no_scilite else catalog_scilite(catalog),
    )
    write_tsv(df, data_dir() / "audit" / "acronym_collisions.tsv")


def _blind_dir() -> Path:
    return data_dir() / "review" / "gp2" / "blind"


def cmd_blind_prep(args) -> None:
    """Split GP2 full texts into chunks for blind annotation (see annotagent.eval.blind)."""
    texts = {p.stem: p.read_text(encoding="utf-8") for p in sorted((data_dir() / "review" / "gp2" / "texts").glob("*.txt"))}
    out = _blind_dir()
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    work = blind.chunk_texts(texts, args.max_chars)
    for w in work:
        (out / "chunks" / f"{w['paper_id']}.part{w['chunk']}.txt").write_text(w.pop("text"), encoding="utf-8")
    (out / "workitems.json").write_text(json.dumps(work))
    logger.info("Wrote %d chunks and %s", len(work), out / "workitems.json")


def _blind_items():
    out = _blind_dir()
    work = json.loads((out / "workitems.json").read_text())
    rows, rejected, problems = blind.load_annotations(work, out / "annotations", out / "chunks")
    if problems:
        raise RuntimeError(f"{len(problems)} annotation files unusable; redo them first: {problems}")
    write_rejected(rejected, out / "rejected_blind.tsv")
    items = blind.merge_items(rows)
    write_tsv(items, out / "blind_annotations.tsv")
    review = blind.tool_gold(read_tsv(data_dir() / "review" / "gp2" / "annotation_review.tsv"))
    return items, review


def cmd_blind_candidates(args) -> None:
    """Validate blind annotations and write the verification candidates."""
    out = _blind_dir()
    items, review = _blind_items()
    cand = blind.candidates(items, review)
    write_tsv(cand, out / "candidates.tsv")
    work = []
    for w, part in blind.verify_work(cand):
        write_tsv(part[["cand_id", "span_text", "entity_type", "normalized_id", "n_occurrences", "example_context",
                        "tool_items"]], out / "verify_items" / f"{w['p']}.part{w['k']}.tsv")
        work.append(w)
    (out / "verify_workitems.json").write_text(json.dumps(work))


def cmd_blind_score(args) -> None:
    """Build the recall gold from blind annotation + verification and score SciLite/PubTator3 recall."""
    out = _blind_dir()
    items, review = _blind_items()
    cand = read_tsv(out / "candidates.tsv")
    fresh = blind.candidates(items, review)
    if fresh["cand_id"].tolist() != cand["cand_id"].tolist() or (fresh["span_norm"] != cand["span_norm"]).any():
        raise RuntimeError("Candidates changed since verification; rerun blind-candidates and the verification")
    checks, problems = blind.load_checks(json.loads((out / "verify_workitems.json").read_text()), out / "verify")
    if problems and not args.allow_missing:
        raise RuntimeError(f"Verification incomplete: {problems} (use --allow-missing to score anyway)")
    checked = cand.merge(checks, on="cand_id", how="left").fillna("")
    write_tsv(checked, out / "candidates_checked.tsv")
    pt = read_tsv(_corpus_dir("gp2") / "pubtator3.tsv")
    fulltext = set(pt.loc[~pt["section"].str.lower().isin(["title", "abstract"]), "paper_id"])
    gold_df = blind.add_hits(blind.build_gold(items, checked, review), review, items, fulltext)
    write_tsv(gold_df, out / "gold_recall.tsv")
    write_tsv(blind.recall_summary(gold_df), out / "recall_summary.tsv")
    write_tsv(blind.top_misses(gold_df), out / "tool_misses_top.tsv")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    p = argparse.ArgumentParser(prog="annotagent", description=__doc__.splitlines()[0])
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging")
    p.add_argument("--catalog-dir", help="CARD Catalog checkout (default: $CARD_CATALOG_DIR)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("schema", help=cmd_schema.__doc__)
    s.add_argument("--out", default=str(PROJECT_ROOT / "schemas" / "annotation.schema.json"))
    s.set_defaults(func=cmd_schema)

    s = sub.add_parser("corpus", help=cmd_corpus.__doc__)
    s.add_argument("--resource", default="GP2", help="Resource abbreviation (also the corpus name)")
    s.set_defaults(func=cmd_corpus)

    for name, func in (("scilite", cmd_scilite), ("pubtator", cmd_pubtator)):
        s = sub.add_parser(name, help=func.__doc__)
        s.add_argument("--corpus", default="gp2")
        if name == "pubtator":
            s.add_argument("--abstract-only", action="store_true", help="Do not request full text")
        s.set_defaults(func=func)

    s = sub.add_parser("craft", help=cmd_craft.__doc__)
    s.add_argument("--craft-dir", help="CRAFT checkout (default: $CRAFT_DIR or <cache>/craft)")
    s.set_defaults(func=cmd_craft)

    s = sub.add_parser("europepmc", help=cmd_europepmc.__doc__)
    s.add_argument("--corpus", default="craft")
    s.set_defaults(func=cmd_europepmc)

    s = sub.add_parser("score-gold", help=cmd_score_gold.__doc__)
    s.add_argument("--corpus", default="craft")
    s.add_argument("--gold", default="gold.tsv", help="Gold file name in the corpus directory")
    s.add_argument("--compare", nargs="+", default=["pubtator3", "scilite"], help="Corpus file stems to score")
    s.add_argument("--refresh-mappings", action="store_true", help="Re-download ID mapping files")
    s.set_defaults(func=cmd_score_gold)

    s = sub.add_parser("ontologies", help=cmd_ontologies.__doc__)
    s.add_argument("--prefixes", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS)
    s.set_defaults(func=cmd_ontologies)

    s = sub.add_parser("link-task", help=cmd_link_task.__doc__)
    s.set_defaults(func=cmd_link_task)

    s = sub.add_parser("link", help=cmd_link.__doc__)
    s.add_argument("--corpus", choices=["craft", "gp2", "gp2_full"], required=True)
    s.add_argument("--method", choices=["exact", "sieve", "sources"], required=True)
    s.set_defaults(func=cmd_link)

    s = sub.add_parser("link-score", help=cmd_link_score.__doc__)
    s.add_argument("--corpora", nargs="+", default=["craft", "gp2", "gp2_full"])
    s.set_defaults(func=cmd_link_score)

    s = sub.add_parser("link-gpu", help=cmd_link_gpu.__doc__)
    s.add_argument("--config", required=True, help="YAML stage config, e.g. configs/linking/sapbert.yaml")
    s.add_argument("--corpora", nargs="+", help="Override the config's corpora")
    s.set_defaults(func=cmd_link_gpu)

    s = sub.add_parser("adjudicate", help=cmd_adjudicate.__doc__)
    s.add_argument("--corpus", default="gp2")
    s.add_argument("--source", default="scilite", help="Corpus file stem to adjudicate")
    s.add_argument("--with-text", action="store_true", help="Use PubTator3 full text for in-document definitions")
    s.set_defaults(func=cmd_adjudicate)

    s = sub.add_parser("sample", help=cmd_sample.__doc__)
    s.add_argument("--corpus", default="gp2")
    s.add_argument("--source", default="scilite")
    s.add_argument("--types", default="gene_protein", help="Comma-separated entity types")
    s.add_argument("--n", type=int, default=None, help="Target rows (stratified); default: all")
    s.add_argument("--seed", type=int, default=13)
    s.add_argument("--no-collapse", action="store_true", help="One row per raw mention")
    s.add_argument("--force", action="store_true", help="Overwrite an existing sheet")
    s.set_defaults(func=cmd_sample)

    s = sub.add_parser("score", help=cmd_score.__doc__)
    s.add_argument("--corpus", default="gp2")
    s.add_argument("--sheet", required=True, help="Labelled sheet TSV")
    s.add_argument("--compare", nargs="*", default=[], help="Corpus file stems to compare, e.g. pubtator3")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("audit-collisions", help=cmd_audit_collisions.__doc__)
    s.add_argument("--refresh-hgnc", action="store_true")
    s.add_argument("--no-scilite", action="store_true", help="Skip SciLite mention counts")
    s.set_defaults(func=cmd_audit_collisions)

    s = sub.add_parser("blind-prep", help=cmd_blind_prep.__doc__)
    s.add_argument("--max-chars", type=int, default=40000)
    s.set_defaults(func=cmd_blind_prep)

    s = sub.add_parser("blind-candidates", help=cmd_blind_candidates.__doc__)
    s.set_defaults(func=cmd_blind_candidates)

    s = sub.add_parser("blind-score", help=cmd_blind_score.__doc__)
    s.add_argument("--allow-missing", action="store_true", help="Score even if some verification files are missing")
    s.set_defaults(func=cmd_blind_score)
    return p


def main(argv: list[str] | None = None) -> None:
    """Run the CLI."""
    load_dotenv(PROJECT_ROOT / ".env")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        args.func(args)
    except Exception:
        logger.error("annotagent %s failed", args.command, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
