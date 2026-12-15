"""Shared fixtures for the Day 08 test suite."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest

from ticket_leakage.config import TARGET_COLUMN
from ticket_leakage.data import generate_tickets
from ticket_leakage.experiment import run_experiment
from ticket_leakage.pipeline import build_baseline_pipeline, clean_feature_set
from ticket_leakage.preparation import prepare_modeling_data
from ticket_leakage.splits import stratified_split


@pytest.fixture(scope="session")
def raw_tickets():
    return generate_tickets(n_rows=600, seed=7)


@pytest.fixture(scope="session")
def prepared_tickets(raw_tickets):
    modeling, _report = prepare_modeling_data(raw_tickets)
    return modeling


@pytest.fixture(scope="session")
def split(prepared_tickets):
    return stratified_split(
        prepared_tickets,
        target=TARGET_COLUMN,
        val_size=0.2,
        test_size=0.2,
        seed=13,
    )


@pytest.fixture(scope="session")
def clean_pipeline(prepared_tickets, split):
    features = clean_feature_set()
    train = prepared_tickets.iloc[split.train]
    pipeline = build_baseline_pipeline(random_state=13, tfidf_min_df=2)
    pipeline.fit(
        train[list(features.all_features())],
        train[TARGET_COLUMN],
    )
    return pipeline


@pytest.fixture(scope="session")
def experiment_frame():
    return generate_tickets(n_rows=500, seed=5)


@pytest.fixture(scope="session")
def experiment_result(experiment_frame):
    return run_experiment(frame=experiment_frame, seed=5)
