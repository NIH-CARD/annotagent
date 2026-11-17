"""TSV read/write helpers that enforce the project's table conventions."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

VALIDATION_ERRORS_COL = "_validation_errors"


def read_tsv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a TSV as all-string columns with empty strings for missing values.

    Args:
        path: File to read.
        **kwargs: Extra arguments for `pandas.read_csv` (e.g. `usecols`).

    Returns:
        DataFrame with `dtype=str` and no NaN.
    """
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, **kwargs).fillna("")
    logger.info("Read %d rows from %s", len(df), path)
    return df


def write_tsv(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame as TSV, creating parent directories.

    Args:
        df: Table to write.
        path: Destination file.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)
    logger.info("Wrote %d rows to %s", len(df), path)
    return path


def write_rejected(df: pd.DataFrame, path: Path) -> Path | None:
    """Write rejected rows, which must carry a `_validation_errors` column.

    Args:
        df: Rejected rows.
        path: Destination; by convention named `rejected_*.tsv`.

    Returns:
        The path written, or None if there was nothing to write.

    Raises:
        ValueError: If the `_validation_errors` column is missing.
    """
    if VALIDATION_ERRORS_COL not in df.columns:
        raise ValueError(f"Rejected rows must have a {VALIDATION_ERRORS_COL} column")
    if df.empty:
        return None
    logger.warning("%d rows rejected; see %s", len(df), path)
    return write_tsv(df, path)
