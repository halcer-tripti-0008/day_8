"""Turning a raw export into a modeling frame without duplicate leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .config import (
    DUPLICATE_SIGNATURE_COLUMNS,
    TARGET_COLUMN,
)
from .utils import to_jsonable


@dataclass(frozen=True)
class PreparationReport:
    rows_in: int
    rows_missing_label: int
    rows_duplicate: int
    rows_out: int

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "rows_in": self.rows_in,
                "rows_missing_label": self.rows_missing_label,
                "rows_duplicate": self.rows_duplicate,
                "rows_out": self.rows_out,
                "missing_label_share": (
                    round(self.rows_missing_label / self.rows_in, 6)
                    if self.rows_in
                    else 0.0
                ),
                "duplicate_share": (
                    round(self.rows_duplicate / self.rows_in, 6)
                    if self.rows_in
                    else 0.0
                ),
            }
        )


def prepare_modeling_data(
    frame: pd.DataFrame,
    target: str = TARGET_COLUMN,
    signature_columns: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, PreparationReport]:
    """Drop unlabeled rows, then deduplicate on content before any split.

    Order matters: an unlabeled duplicate is removed first, so a labeled copy
    of the same ticket survives. Deduplication happens *before* splitting so
    the same content can never appear in both train and test.
    """
    if target not in frame.columns:
        raise ValueError("Target column '{}' is missing.".format(target))

    rows_in = int(len(frame))
    labeled = frame.loc[frame[target].notna()].copy()
    missing_label = int(rows_in - len(labeled))

    columns = list(signature_columns or DUPLICATE_SIGNATURE_COLUMNS)
    present = [column for column in columns if column in labeled.columns]
    if not present:
        raise ValueError(
            "None of the duplicate signature columns are present in the frame."
        )

    before_dedupe = len(labeled)
    deduplicated = labeled.drop_duplicates(subset=present, keep="first")
    duplicates = int(before_dedupe - len(deduplicated))

    modeling = deduplicated.reset_index(drop=True)
    report = PreparationReport(
        rows_in=rows_in,
        rows_missing_label=missing_label,
        rows_duplicate=duplicates,
        rows_out=int(len(modeling)),
    )
    return modeling, report
