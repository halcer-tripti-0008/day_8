"""Task C: reproducible, leak-aware split strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    CATEGORY_LABELS,
    DEFAULT_SEED,
    DUPLICATE_SIGNATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)
from .utils import fingerprint, to_jsonable


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    n_samples: int
    strategy: str
    seed: int

    def __post_init__(self) -> None:
        for name in ("train", "val", "test"):
            array = np.asarray(getattr(self, name))
            if array.ndim != 1:
                raise ValueError("{} indices must be one-dimensional".format(name))
            if array.dtype.kind == "f":
                if not np.all(np.equal(np.mod(array, 1), 0)):
                    raise ValueError(
                        "{} indices must be whole numbers".format(name)
                    )
                array = array.astype(int)
                object.__setattr__(self, name, array)
            elif array.dtype.kind not in "iu":
                raise ValueError(
                    "{} indices must be integers, got dtype {}".format(
                        name, array.dtype
                    )
                )
            if len(array) and (
                int(array.min()) < 0 or int(array.max()) >= self.n_samples
            ):
                raise ValueError(
                    "{} indices fall outside [0, {})".format(name, self.n_samples)
                )
        assert_disjoint([self.train, self.val, self.test])
        covered = np.concatenate([self.train, self.val, self.test])
        if len(np.unique(covered)) != self.n_samples:
            raise ValueError(
                "train/val/test indices must cover every sample exactly once"
            )

    def sizes(self) -> dict[str, int]:
        return {
            "train": int(len(self.train)),
            "val": int(len(self.val)),
            "test": int(len(self.test)),
        }

    def index_fingerprint(self) -> str:
        return fingerprint(
            {
                "train": np.asarray(self.train).tolist(),
                "val": np.asarray(self.val).tolist(),
                "test": np.asarray(self.test).tolist(),
                "n_samples": self.n_samples,
                "strategy": self.strategy,
                "seed": self.seed,
            }
        )

    def as_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "strategy": self.strategy,
                "seed": self.seed,
                "n_samples": self.n_samples,
                "sizes": self.sizes(),
                "index_fingerprint": self.index_fingerprint(),
            }
        )


def assert_disjoint(arrays: Iterable[Sequence[int]]) -> None:
    """Raise ValueError if any two index collections overlap."""
    seen: set[int] = set()
    for position, array in enumerate(arrays):
        values = {int(value) for value in array}
        overlap = seen & values
        if overlap:
            sample = ", ".join(str(value) for value in sorted(overlap)[:5])
            raise ValueError(
                "Index collections overlap (first observed in group {}): {}".format(
                    position, sample
                )
            )
        seen |= values


def _validate_fractions(val_size: float, test_size: float) -> None:
    for name, value in (("val_size", val_size), ("test_size", test_size)):
        if not isinstance(value, (int, float)) or not (0.0 <= float(value) < 1.0):
            raise ValueError("{} must be in [0, 1), got {!r}".format(name, value))
    if val_size + test_size >= 1.0:
        raise ValueError(
            "val_size + test_size must be below 1.0 so a training set remains"
        )


def stratified_split(
    frame: pd.DataFrame,
    target: str = TARGET_COLUMN,
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> SplitIndices:
    """Reproducible stratified train/validation/test split.

    Stratification keeps rare categories represented in every split. The
    caller must prepare the frame first (drop missing labels and duplicates).
    """
    if target not in frame.columns:
        raise ValueError("Target column '{}' is missing.".format(target))
    _validate_fractions(val_size, test_size)
    if val_size <= 0.0:
        raise ValueError("stratified_split requires val_size > 0")
    if frame[target].isna().any():
        raise ValueError(
            "Target contains missing labels; call prepare_modeling_data first."
        )

    labels = frame[target].to_numpy()
    counts = pd.Series(labels).value_counts()
    minimum = int(counts.min()) if len(counts) else 0
    if minimum < 5:
        raise ValueError(
            "Every class needs at least 5 rows to build train/val/test; "
            "smallest class has {}.".format(minimum)
        )

    positions = np.arange(len(frame))
    relative_val = val_size / (1.0 - test_size)
    train_val_positions, test_positions = train_test_split(
        positions,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )
    train_positions, val_positions = train_test_split(
        train_val_positions,
        test_size=relative_val,
        random_state=seed,
        stratify=labels[train_val_positions],
    )

    strategy = "stratified_random_val{:.0f}_test{:.0f}".format(
        val_size * 100, test_size * 100
    )
    return SplitIndices(
        train=np.sort(train_positions),
        val=np.sort(val_positions),
        test=np.sort(test_positions),
        n_samples=len(frame),
        strategy=strategy,
        seed=int(seed),
    )


def time_based_split(
    frame: pd.DataFrame,
    timestamp: str = TIME_COLUMN,
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> SplitIndices:
    """Chronological split: oldest rows train, newest rows test.

    ``val_size=0.0`` is allowed and returns an empty validation array, which is
    useful for a pure forward-looking holdout diagnostic.
    """
    if timestamp not in frame.columns:
        raise ValueError("Timestamp column '{}' is missing.".format(timestamp))
    _validate_fractions(val_size, test_size)
    if not pd.api.types.is_datetime64_any_dtype(frame[timestamp]):
        raise ValueError("Column '{}' must be datetime typed.".format(timestamp))
    if frame[timestamp].isna().any():
        raise ValueError("Timestamp column contains missing values.")

    n_samples = len(frame)
    n_test = max(1, int(round(n_samples * test_size)))
    n_val = int(round(n_samples * val_size)) if val_size > 0 else 0
    n_train = n_samples - n_val - n_test
    if n_train < 2:
        raise ValueError(
            "Not enough rows for a chronological train set; got {}.".format(n_train)
        )

    ordered = np.argsort(frame[timestamp].to_numpy(), kind="stable")
    train_positions = ordered[:n_train]
    val_positions = ordered[n_train : n_train + n_val]
    test_positions = ordered[n_train + n_val :]

    strategy = "time_ordered_val{:.0f}_test{:.0f}".format(
        val_size * 100, test_size * 100
    )
    return SplitIndices(
        train=np.sort(train_positions),
        val=np.sort(val_positions),
        test=np.sort(test_positions),
        n_samples=n_samples,
        strategy=strategy,
        seed=int(seed),
    )


def content_signature(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | None = None,
) -> pd.Series:
    """A deterministic content key per row, ignoring ticket id."""
    requested = list(columns or DUPLICATE_SIGNATURE_COLUMNS)
    present = [column for column in requested if column in frame.columns]
    if not present:
        raise ValueError(
            "None of the duplicate signature columns are present in the frame."
        )
    signature_frame = frame[present].copy()
    for column in present:
        if pd.api.types.is_datetime64_any_dtype(signature_frame[column]):
            signature_frame[column] = signature_frame[column].astype(str)
        else:
            signature_frame[column] = (
                signature_frame[column]
                .astype(object)
                .where(signature_frame[column].notna(), "<NA>")
                .astype(str)
            )
    return signature_frame.agg("|".join, axis=1)


def find_cross_split_duplicates(
    frame: pd.DataFrame,
    split: SplitIndices,
    columns: tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Return signatures that appear in more than one split."""
    if len(frame) != split.n_samples:
        raise ValueError(
            "Frame length ({}) does not match split size ({}).".format(
                len(frame), split.n_samples
            )
        )
    signature = content_signature(frame, columns).tolist()
    owner = np.empty(split.n_samples, dtype=object)
    owner[split.train] = "train"
    owner[split.val] = "val"
    owner[split.test] = "test"

    positions_by_signature: dict[str, list[int]] = {}
    for position, key in enumerate(signature):
        positions_by_signature.setdefault(key, []).append(position)

    duplicates: dict[str, list[str]] = {}
    for key, positions in positions_by_signature.items():
        if len(positions) < 2:
            continue
        splits = {owner[position] for position in positions}
        if len(splits) > 1:
            duplicates[key] = sorted(splits)
    return {key: duplicates[key] for key in sorted(duplicates)}


def assert_no_cross_split_duplicates(
    frame: pd.DataFrame,
    split: SplitIndices,
    columns: tuple[str, ...] | None = None,
) -> None:
    duplicates = find_cross_split_duplicates(frame, split, columns)
    if duplicates:
        raise ValueError(
            "Duplicate content appears across splits ({} signatures); "
            "deduplicate before splitting.".format(len(duplicates))
        )


def summarize_split(
    frame: pd.DataFrame,
    split: SplitIndices,
    target: str = TARGET_COLUMN,
    justification: str = "",
) -> dict[str, Any]:
    """Describe sizes, class balance and integrity of a split."""
    if len(frame) != split.n_samples:
        raise ValueError(
            "Frame length ({}) does not match split size ({}).".format(
                len(frame), split.n_samples
            )
        )
    sizes = split.sizes()
    class_counts: dict[str, dict[str, int]] = {}
    class_proportions: dict[str, dict[str, float]] = {}
    for name in ("train", "val", "test"):
        positions = getattr(split, name)
        if len(positions) == 0:
            class_counts[name] = {}
            class_proportions[name] = {}
            continue
        subset = frame.iloc[positions]
        counts = subset[target].value_counts()
        total = int(len(subset))
        class_counts[name] = {
            label: int(counts.get(label, 0)) for label in CATEGORY_LABELS
        }
        class_proportions[name] = {
            label: round(value / total, 6)
            for label, value in class_counts[name].items()
        }

    drift = 0.0
    if class_proportions.get("train") and class_proportions.get("test"):
        drift = max(
            abs(
                class_proportions["train"][label]
                - class_proportions["test"][label]
            )
            for label in CATEGORY_LABELS
        )

    duplicates = find_cross_split_duplicates(frame, split)
    return to_jsonable(
        {
            "strategy": split.strategy,
            "seed": split.seed,
            "n_samples": split.n_samples,
            "sizes": sizes,
            "test_share": round(sizes["test"] / split.n_samples, 6),
            "val_share": round(sizes["val"] / split.n_samples, 6),
            "class_counts": class_counts,
            "class_proportions": class_proportions,
            "max_train_test_class_share_delta": round(drift, 6),
            "cross_split_duplicate_signatures": len(duplicates),
            "overlap_free": True,
            "index_fingerprint": split.index_fingerprint(),
            "justification": justification,
        }
    )
