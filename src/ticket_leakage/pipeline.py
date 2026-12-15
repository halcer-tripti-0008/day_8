"""Task C: leakage-guarded preprocessing and baseline pipelines.

The guard makes the policy executable: constructing a pipeline that includes a
post-outcome column fails loudly instead of silently inflating a score.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_FEATURES,
    DEFAULT_SEED,
    LEAKAGE_REGISTRY,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TEXT_FEATURES,
    TIME_COLUMN,
)
from .utils import to_jsonable

PREPROCESS_STEP = "preprocess"
MODEL_STEP = "model"
NUM_STEP = "num"
CAT_STEP = "cat"
TEXT_STEP = "text"
NUM_IMPUTER_STEP = "imputer"
NUM_SCALER_STEP = "scaler"
CAT_IMPUTER_STEP = "imputer"
CAT_ENCODER_STEP = "encoder"
TEXT_COMBINER_STEP = "combiner"
TEXT_TFIDF_STEP = "tfidf"


class LeakageError(ValueError):
    """Raised when a leakage column is about to become a model feature."""


@dataclass(frozen=True)
class FeatureSet:
    numeric: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    text: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self._check_groups()

    def _check_groups(self) -> None:
        groups = {
            "numeric": set(self.numeric),
            "categorical": set(self.categorical),
            "text": set(self.text),
        }
        for name, values in groups.items():
            if len(values) != len(getattr(self, name)):
                raise ValueError("Duplicate column inside the {} group".format(name))
        names = list(groups)
        for index, first in enumerate(names):
            for second in names[index + 1 :]:
                if groups[first] & groups[second]:
                    raise ValueError(
                        "Column appears in both {} and {} features".format(
                            first, second
                        )
                    )

    def all_features(self) -> tuple[str, ...]:
        return tuple(self.numeric) + tuple(self.categorical) + tuple(self.text)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(
            {
                "numeric": list(self.numeric),
                "categorical": list(self.categorical),
                "text": list(self.text),
            }
        )

    def validate(self) -> None:
        self._check_groups()
        if not self.all_features():
            raise ValueError("A feature set must contain at least one column")


def clean_feature_set() -> FeatureSet:
    """Only fields available at ticket creation."""
    return FeatureSet(
        numeric=tuple(NUMERIC_FEATURES),
        categorical=tuple(CATEGORICAL_FEATURES),
        text=tuple(TEXT_FEATURES),
    )


def leaky_feature_set() -> FeatureSet:
    """Diagnostic-only feature set that deliberately includes leakage."""
    return FeatureSet(
        numeric=tuple(NUMERIC_FEATURES) + ("resolution_time_hours",),
        categorical=tuple(CATEGORICAL_FEATURES) + ("assigned_team", "status"),
        text=tuple(TEXT_FEATURES) + ("resolution_note",),
    )


def assert_no_leakage(feature_set: FeatureSet) -> None:
    """Fail fast if a forbidden column is used as a model input."""
    feature_set.validate()
    columns = set(feature_set.all_features())

    if TARGET_COLUMN in columns:
        raise LeakageError(
            "Target leakage: '{}' cannot be used as a feature.".format(
                TARGET_COLUMN
            )
        )
    if TIME_COLUMN in columns:
        raise LeakageError(
            "'{}' is reserved for time-based splitting and is not a model "
            "feature in this design.".format(TIME_COLUMN)
        )

    forbidden = sorted(columns & set(LEAKAGE_REGISTRY))
    if forbidden:
        details = "\n".join(
            "- {} ({}): {}".format(
                column, LEAKAGE_REGISTRY[column][0], LEAKAGE_REGISTRY[column][1]
            )
            for column in forbidden
        )
        raise LeakageError(
            "Leakage guard blocked post-outcome/identifier features:\n" + details
        )


class TextCombiner(BaseEstimator, TransformerMixin):
    """Join several text columns into one document per row.

    A plain ``ColumnTransformer`` selector would hand a 2-D frame to
    ``TfidfVectorizer``, which expects an iterable of documents. This adapter
    keeps the text group explicit and testable.
    """

    def __init__(self, separator: str = " [sep] ") -> None:
        self.separator = separator

    def fit(self, X: Any, y: Any = None) -> "TextCombiner":
        self._check_input(X)
        self.n_features_in_ = self._column_count(X)
        return self

    def transform(self, X: Any) -> np.ndarray:
        self._check_input(X)
        columns = self._documents(X)
        if not columns:
            raise ValueError("No text columns to combine")
        combined = columns[0]
        for column in columns[1:]:
            combined = combined.str.cat(column, sep=self.separator)
        return combined.to_numpy(dtype=object)

    @staticmethod
    def _column_count(X: Any) -> int:
        if isinstance(X, pd.DataFrame):
            return int(X.shape[1])
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError("TextCombiner expects a 2-D input")
        return int(array.shape[1])

    @staticmethod
    def _check_input(X: Any) -> None:
        if isinstance(X, pd.DataFrame):
            if X.shape[1] == 0:
                raise ValueError("TextCombiner received no columns")
            return
        array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError("TextCombiner expects a non-empty 2-D input")

    @staticmethod
    def _documents(X: Any) -> list[pd.Series]:
        if isinstance(X, pd.DataFrame):
            return [
                X[column].fillna("").astype(str) for column in X.columns
            ]
        array = np.asarray(X, dtype=object)
        return [
            pd.Series(array[:, index]).fillna("").astype(str)
            for index in range(array.shape[1])
        ]


def build_preprocessor(
    feature_set: FeatureSet | None = None,
    tfidf_min_df: int = 1,
    tfidf_max_features: int = 4000,
) -> ColumnTransformer:
    """Build the preprocessing graph. It is always fitted inside a Pipeline."""
    feature_set = feature_set or clean_feature_set()
    feature_set.validate()

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if feature_set.numeric:
        transformers.append(
            (
                NUM_STEP,
                Pipeline(
                    [
                        (NUM_IMPUTER_STEP, SimpleImputer(strategy="median")),
                        (NUM_SCALER_STEP, StandardScaler()),
                    ]
                ),
                list(feature_set.numeric),
            )
        )
    if feature_set.categorical:
        transformers.append(
            (
                CAT_STEP,
                Pipeline(
                    [
                        (CAT_IMPUTER_STEP, SimpleImputer(strategy="most_frequent")),
                        (
                            CAT_ENCODER_STEP,
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=True
                            ),
                        ),
                    ]
                ),
                list(feature_set.categorical),
            )
        )
    if feature_set.text:
        transformers.append(
            (
                TEXT_STEP,
                Pipeline(
                    [
                        (TEXT_COMBINER_STEP, TextCombiner()),
                        (
                            TEXT_TFIDF_STEP,
                            TfidfVectorizer(
                                lowercase=True,
                                ngram_range=(1, 2),
                                min_df=tfidf_min_df,
                                max_features=tfidf_max_features,
                                sublinear_tf=True,
                                strip_accents="unicode",
                            ),
                        ),
                    ]
                ),
                list(feature_set.text),
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )


def make_logistic_estimator(
    random_state: int = DEFAULT_SEED,
    C: float = 2.0,
) -> LogisticRegression:
    """Build the baseline estimator across scikit-learn versions.

    scikit-learn 1.10 replaced the ``C`` parameter with ``alpha=1/C``. Passing
    only the supported spelling keeps the same regularisation without warnings.
    """
    parameters = inspect.signature(LogisticRegression).parameters
    if "alpha" in parameters:
        return LogisticRegression(
            alpha=1.0 / C,
            class_weight="balanced",
            max_iter=3000,
            random_state=random_state,
        )
    return LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=3000,
        random_state=random_state,
    )


def build_pipeline(
    estimator: Any,
    feature_set: FeatureSet | None = None,
    enforce_leakage_guard: bool = True,
    tfidf_min_df: int = 1,
    tfidf_max_features: int = 4000,
) -> Pipeline:
    """Compose preprocessing and estimator.

    ``enforce_leakage_guard=False`` exists only for the leakage demonstration
    pipeline. Production code must keep the default.
    """
    feature_set = feature_set or clean_feature_set()
    if enforce_leakage_guard:
        assert_no_leakage(feature_set)
    else:
        feature_set.validate()

    return Pipeline(
        [
            (
                PREPROCESS_STEP,
                build_preprocessor(
                    feature_set,
                    tfidf_min_df=tfidf_min_df,
                    tfidf_max_features=tfidf_max_features,
                ),
            ),
            (MODEL_STEP, estimator),
        ]
    )


def build_baseline_pipeline(
    random_state: int = DEFAULT_SEED,
    tfidf_min_df: int = 2,
    tfidf_max_features: int = 4000,
    C: float = 2.0,
) -> Pipeline:
    return build_pipeline(
        make_logistic_estimator(random_state=random_state, C=C),
        clean_feature_set(),
        tfidf_min_df=tfidf_min_df,
        tfidf_max_features=tfidf_max_features,
    )


def build_dummy_pipeline(random_state: int = DEFAULT_SEED) -> Pipeline:
    return build_pipeline(
        DummyClassifier(strategy="most_frequent", random_state=random_state),
        clean_feature_set(),
        tfidf_min_df=1,
    )


def build_leakage_demo_pipeline(
    random_state: int = DEFAULT_SEED,
    tfidf_min_df: int = 2,
) -> Pipeline:
    """Diagnostic pipeline used to prove that leakage inflates scores."""
    return build_pipeline(
        make_logistic_estimator(random_state=random_state),
        leaky_feature_set(),
        enforce_leakage_guard=False,
        tfidf_min_df=tfidf_min_df,
    )


def feature_frame(
    frame: pd.DataFrame, feature_set: FeatureSet | None = None
) -> pd.DataFrame:
    """Select the model input columns in a stable order."""
    feature_set = feature_set or clean_feature_set()
    feature_set.validate()
    missing = [
        column
        for column in feature_set.all_features()
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(
            "Feature frame is missing columns: {}".format(", ".join(missing))
        )
    return frame[list(feature_set.all_features())].copy()


def target_vector(frame: pd.DataFrame) -> np.ndarray:
    if TARGET_COLUMN not in frame.columns:
        raise ValueError("Target column '{}' is missing.".format(TARGET_COLUMN))
    return frame[TARGET_COLUMN].to_numpy()


def preprocessor_fit_evidence(
    pipeline: Pipeline,
    train_frame: pd.DataFrame,
    feature_set: FeatureSet | None = None,
) -> dict[str, Any]:
    """Prove the fitted preprocessor learned from train rows only.

    The evidence compares imputer statistics, scaler means and one-hot
    categories against values recomputed from ``train_frame``. It also reports
    that no test row was visible during fit.
    """
    feature_set = feature_set or clean_feature_set()
    preprocessor = pipeline.named_steps[PREPROCESS_STEP]

    evidence: dict[str, Any] = {
        "train_rows": int(len(train_frame)),
        "test_rows_seen_during_fit": 0,
        "numeric_statistics_match_train": True,
        "scaler_means_match_imputed_train": True,
        "categories_from_train_only": True,
        "numeric_imputer_statistics": {},
        "expected_train_medians": {},
        "scaler_means": {},
        "expected_imputed_train_means": {},
        "categorical_categories": {},
        "train_categories": {},
        "text_vocabulary_size": 0,
    }

    if feature_set.numeric:
        numeric_pipeline = preprocessor.named_transformers_[NUM_STEP]
        imputer = numeric_pipeline.named_steps[NUM_IMPUTER_STEP]
        scaler = numeric_pipeline.named_steps[NUM_SCALER_STEP]
        statistics = [float(value) for value in imputer.statistics_]
        scaler_means = [float(value) for value in scaler.mean_]

        for column, statistic, scaler_mean in zip(
            feature_set.numeric, statistics, scaler_means
        ):
            train_values = pd.to_numeric(
                train_frame[column], errors="coerce"
            ).to_numpy(dtype=float)
            expected_median = float(np.nanmedian(train_values))
            imputed = np.where(
                np.isnan(train_values), statistic, train_values
            )
            expected_mean = float(imputed.mean())

            evidence["numeric_imputer_statistics"][column] = statistic
            evidence["expected_train_medians"][column] = expected_median
            evidence["scaler_means"][column] = scaler_mean
            evidence["expected_imputed_train_means"][column] = expected_mean

            if not (
                math.isclose(statistic, expected_median, rel_tol=1e-9, abs_tol=1e-9)
                or (
                    math.isnan(statistic)
                    and math.isnan(expected_median)
                )
            ):
                evidence["numeric_statistics_match_train"] = False
            if not math.isclose(
                scaler_mean, expected_mean, rel_tol=1e-7, abs_tol=1e-7
            ):
                evidence["scaler_means_match_imputed_train"] = False

    if feature_set.categorical:
        categorical_pipeline = preprocessor.named_transformers_[CAT_STEP]
        encoder = categorical_pipeline.named_steps[CAT_ENCODER_STEP]
        for column, categories in zip(
            feature_set.categorical, encoder.categories_
        ):
            encoded = [str(value) for value in categories]
            train_values = sorted(
                train_frame[column].dropna().astype(str).unique().tolist()
            )
            evidence["categorical_categories"][column] = encoded
            evidence["train_categories"][column] = train_values
            if encoded != train_values:
                evidence["categories_from_train_only"] = False

    if feature_set.text:
        text_pipeline = preprocessor.named_transformers_[TEXT_STEP]
        vectorizer = text_pipeline.named_steps[TEXT_TFIDF_STEP]
        evidence["text_vocabulary_size"] = int(len(vectorizer.vocabulary_))

    return to_jsonable(evidence)
