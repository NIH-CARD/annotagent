"""Command-line entry point: `annotagent <command>`.

Corpus files live under `<data>/corpus/<name>/` with fixed names, so commands
chain without path plumbing:
  manifest.tsv, scilite.tsv, pubtator3.tsv, adjudicated_<source>.tsv,
  labelling_sheet_<source>.tsv, gold.tsv (CRAFT), scores/, rejected_*.tsv,
  suppressed_*.tsv, scores/unaligned_*.tsv
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from annotagent import corpus as corpus_mod
from annotagent.adapters import craft, europepmc, pubtator, scilite
from annotagent.audit.acronym_collisions import find_collisions
from annotagent.eval import align, gold, sampler, score
from annotagent.io import read_tsv, write_rejected, write_tsv
from annotagent.paths import (
    PROJECT_ROOT, catalog_dir, catalog_inventory, catalog_misc_publications, catalog_scilite, data_dir,
)
from annotagent.resources import hgnc, mappings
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
