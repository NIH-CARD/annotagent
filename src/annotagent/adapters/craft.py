"""Convert CRAFT gold concept annotations into the contract.

CRAFT (https://github.com/UCDenver-ccp/CRAFT, CC BY 3.0) is a read-only input:
a local checkout located via `--craft-dir` / `CRAFT_DIR` (default `<cache>/craft`).
Only the core annotation set of each ontology is read (not the
`_integrated+extended` / `+extensions` variants), and MONDO without genotypes.

Offsets are relative to the whole article text (`articles/txt/<pmid>.txt`), so
`section` is left empty. Discontinuous annotations (several spans) are stored as
the covering span from the first start to the last end.
"""

import bisect
import logging
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from annotagent.adapters.pubtator import _SENTENCE_BREAK
from annotagent.io import VALIDATION_ERRORS_COL, read_tsv
from annotagent.paths import cache_dir
from annotagent.schema import CONTRACT_COLUMNS, EntityType, validate_frame

logger = logging.getLogger(__name__)

SOURCE = "craft"

# CRAFT annotation set -> (directory under concept-annotation/, entity type)
ANNOTATION_SETS: dict[str, tuple[str, EntityType]] = {
    "CHEBI": ("CHEBI/CHEBI/Annotations", EntityType.CHEMICAL),
    "CL": ("CL/CL/Annotations", EntityType.CELL_TYPE),
    "GO_BP": ("GO/GO_BP/GO_BP/Annotations", EntityType.BIOLOGICAL_PROCESS),
    "GO_CC": ("GO/GO_CC/GO_CC/Annotations", EntityType.CELLULAR_COMPONENT),
    "GO_MF": ("GO/GO_MF/GO_MF/Annotations", EntityType.MOLECULAR_FUNCTION),
    "MONDO": ("MONDO/MONDO_without_genotype_annotations/knowtator-2", EntityType.DISEASE),
    "NCBITaxon": ("NCBITaxon/NCBITaxon/Annotations", EntityType.ORGANISM),
    "PR": ("PR/PR/Annotations", EntityType.GENE_PROTEIN),
    "SO": ("SO/SO/knowtator", EntityType.SEQUENCE_FEATURE),
    "UBERON": ("UBERON/UBERON/knowtator", EntityType.ANATOMY),
}
_OBO_PURL = "http://purl.obolibrary.org/obo/"


def craft_dir(explicit: Path | str | None = None) -> Path:
    """Resolve the CRAFT checkout.

    Args:
        explicit: Path given on the command line; takes precedence over `$CRAFT_DIR`.

    Returns:
        Existing directory path.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    raw = explicit or os.environ.get("CRAFT_DIR")
    path = Path(raw).expanduser().resolve() if raw else cache_dir() / "craft"
    if not (path / "articles" / "txt").is_dir():
        raise FileNotFoundError(f"No CRAFT checkout at {path} (expected articles/txt/); see README")
    return path


def version(root: Path) -> str:
    """Return `craft@<commit>` for a git checkout, or `craft` if git is unavailable."""
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        return f"craft@{commit[:12]}"
    except (OSError, subprocess.CalledProcessError):
        logger.warning("Could not read the CRAFT git commit in %s; source_version is 'craft'", root)
        return "craft"


def manifest(root: Path) -> pd.DataFrame:
    """Build the corpus manifest: one row per CRAFT article.

    Args:
        root: CRAFT checkout.

    Returns:
        Columns paper_id (PMCID), pmid, pmcid, split (train/dev/test), text_path.
    """
    ids = read_tsv(root / "articles" / "ids" / "craft-idmappings.txt", comment="#", header=None,
                   names=["file_name", "pmcid", "pmid"])
    split = {}
    for name in ("train", "dev", "test"):
        path = root / "articles" / "ids" / f"craft-ids-{name}.txt"
        if path.exists():
            split.update({line.strip(): name for line in path.read_text().splitlines() if line.strip()})
    out = pd.DataFrame({
        "paper_id": ids["pmcid"],
        "pmid": ids["pmid"],
        "pmcid": ids["pmcid"],
        "split": ids["pmid"].map(split).fillna(""),
        "text_path": [str(root / "articles" / "txt" / f"{p}.txt") for p in ids["pmid"]],
    })
    logger.info("CRAFT manifest: %d articles (%s)", len(out), out["split"].value_counts().to_dict())
    return out


def class_curie(class_id: str) -> str:
    """Turn a CRAFT class id (`http://purl.obolibrary.org/obo/GO_0005634`, `UBERON:0002435`) into a CURIE."""
    class_id = class_id.strip()
    if class_id.startswith(_OBO_PURL):
        prefix, _, local = class_id[len(_OBO_PURL):].partition("_")
        return f"{prefix}:{local}"
    return class_id


class _Sentences:
    """Sentence lookup for one article, with boundaries computed once (same rule as PubTator3 evidence)."""

    def __init__(self, text: str):
        self.text = text
        breaks = list(_SENTENCE_BREAK.finditer(text))
        self.ends = [m.end() for m in breaks]
        self.starts = [m.start() for m in breaks]

    def around(self, start: int, end: int) -> str:
        """Return the sentence containing [start, end)."""
        i = bisect.bisect_right(self.ends, start)
        left = self.ends[i - 1] if i else 0
        j = bisect.bisect_left(self.starts, end)
        right = self.starts[j] if j < len(self.starts) else len(self.text)
        return self.text[left:right].strip()


def parse_annotation_file(path: Path) -> list[dict]:
    """Parse one CRAFT annotation file, in either Knowtator format.

    Args:
        path: A `knowtator-project` XML (class and spans inside each annotation) or a
            Knowtator v1 XML (spans in `annotation`, class in a linked `classMention`).

    Returns:
        One dict per annotation: class_id, label, spans [(start, end), ...], text.
    """
    root = ET.parse(path).getroot()
    out = []
    if root.tag == "knowtator-project":
        for ann in root.iter("annotation"):
            cls = ann.find("class")
            spans = [(int(s.get("start")), int(s.get("end")), s.text or "") for s in ann.findall("span")]
            if cls is None or not spans:
                continue
            out.append({"class_id": cls.get("id", ""), "label": (cls.get("label") or "").strip("'"),
                        "spans": [(s, e) for s, e, _ in spans], "text": " ... ".join(t for _, _, t in spans)})
        return out
    classes = {cm.get("id"): cm.find("mentionClass") for cm in root.iter("classMention")}
    for ann in root.iter("annotation"):
        mention = ann.find("mention")
        cls = classes.get(mention.get("id")) if mention is not None else None
        spans = [(int(s.get("start")), int(s.get("end"))) for s in ann.findall("span")]
        if cls is None or not spans:
            continue
        out.append({"class_id": cls.get("id", ""), "label": (cls.text or "").strip(),
                    "spans": spans, "text": ann.findtext("spannedText", "")})
    return out


def load(root: Path, sets: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read CRAFT gold annotations as contract rows.

    Single-span annotations whose text does not match the article text at their
    offsets are rejected (`_validation_errors`), never silently dropped.

    Args:
        root: CRAFT checkout.
        sets: Annotation sets to read (keys of `ANNOTATION_SETS`); default all.

    Returns:
        (valid, rejected) DataFrames.
    """
    man = manifest(root)
    texts = {row.pmid: _Sentences(Path(row.text_path).read_text(encoding="utf-8")) for row in man.itertuples()}
    pmcid = dict(zip(man["pmid"], man["pmcid"]))
    src_version = version(root)
    rows, bad = [], []
    n_disc = 0
    for name in sets or list(ANNOTATION_SETS):
        subdir, etype = ANNOTATION_SETS[name]
        files = sorted((root / "concept-annotation" / subdir).glob("*.xml"))
        if not files:
            logger.warning("CRAFT set %s: no files under %s (sparse checkout?)", name, subdir)
        for path in files:
            pmid = path.name.split(".")[0]
            text = texts.get(pmid)
            for ann in parse_annotation_file(path):
                start, end = min(s for s, _ in ann["spans"]), max(e for _, e in ann["spans"])
                n_disc += len(ann["spans"]) > 1
                curie = class_curie(ann["class_id"])
                row = {
                    "paper_id": pmcid.get(pmid, pmid), "section": "", "char_start": start, "char_end": end,
                    "entity_type": etype.value, "normalized_id": curie, "ontology": curie.partition(":")[0],
                    "confidence": "", "source": SOURCE, "source_version": src_version,
                    "source_entity_type": name, "normalized_label": ann["label"],
                }
                if text is None:
                    bad.append({**row, "span_text": ann["text"], VALIDATION_ERRORS_COL: f"no article text for PMID {pmid}"})
                    continue
                row["span_text"] = text.text[start:end]
                row["evidence_sentence"] = text.around(start, end)
                if len(ann["spans"]) == 1 and row["span_text"] != ann["text"]:
                    bad.append({**row, VALIDATION_ERRORS_COL: f"text at offsets {row['span_text']!r} != {ann['text']!r}"})
                    continue
                rows.append(row)
    candidates = pd.DataFrame(rows, columns=CONTRACT_COLUMNS).astype(str)
    valid, rejected = validate_frame(candidates)
    rejected = pd.concat([pd.DataFrame(bad), rejected], ignore_index=True)
    logger.info("CRAFT gold: %d annotations in %d papers (%d rejected); per set %s",
                len(valid), valid["paper_id"].nunique(), len(rejected),
                valid["source_entity_type"].value_counts().to_dict())
    if n_disc:
        logger.info("%d discontinuous CRAFT annotations stored as covering spans", n_disc)
    return valid, rejected
