import asyncio

import pytest

from ai_lab.async_demo import run_concurrent, run_sequential
from ai_lab.ml_overfitting import run_overfitting_comparison


def test_async_concurrent_returns_five_responses_faster() -> None:
    seq_results, seq_time = asyncio.run(run_sequential(count=2))
    conc_results, conc_time = asyncio.run(run_concurrent(count=5))

    assert len(seq_results) == 2
    assert len(conc_results) == 5
    assert conc_time < seq_time


def test_ml_overfitting_deep_tree_overfits_training_noise() -> None:
    result = run_overfitting_comparison(seed=42)
    assert result.tree_train_mse == pytest.approx(0.0)
    assert result.tree_train_mse < result.linear_train_mse
    assert result.tree_test_mse > result.linear_test_mse
