"""Unit tests for the official np.round binary-probability rule."""

from __future__ import annotations

import numpy as np
import pytest

from dataforge.constants import PROBABILITY_RULE
from dataforge.metrics import accuracy, binary_labels_from_probs, recompute_split


def test_exact_half_rounds_to_class_zero_like_official_np_round() -> None:
    half = np.float32(0.5)
    below = np.nextafter(half, np.float32(0.0))
    above = np.nextafter(half, np.float32(1.0))
    probs = np.array([half, below, above, np.float32(0.0), np.float32(1.0)], dtype=np.float32)

    labels = binary_labels_from_probs(probs)

    assert labels.tolist() == [0, 0, 1, 0, 1]
    assert np.array_equal(labels, np.round(probs).astype(np.int64))
    assert labels.dtype == np.int64


def test_official_rounding_at_half_differs_from_greater_equal_rule() -> None:
    truth = np.array([0, 1], dtype=np.int64)
    probs = np.array([0.5, 0.75], dtype=np.float32)

    predicted = binary_labels_from_probs(probs)
    naive_ge = (probs >= 0.5).astype(np.int64)

    assert predicted.tolist() == [0, 1]
    assert accuracy(truth, predicted) == 1.0
    assert naive_ge.tolist() == [1, 1]
    assert accuracy(truth, naive_ge) == 0.5


def test_recompute_split_reports_exact_half_ties_and_counts() -> None:
    truth = np.array([0, 1, 0, 1], dtype=np.int64)
    probs = np.array([0.5, 0.75, 0.25, 0.5], dtype=np.float32)

    result = recompute_split(truth, probs)

    assert result["recomputed"] == pytest.approx(0.75)
    assert result["correct_count"] == 3
    assert result["class_zero_count"] == 2
    assert result["class_one_count"] == 2
    assert result["exact_half_ties"] == {"count": 2, "indices": [0, 3], "labels": [0, 1]}
    assert result["rule"] == PROBABILITY_RULE


@pytest.mark.parametrize("bad", [np.array([0.5, np.nan]), np.array([0.5, np.inf])])
def test_binary_labels_rejects_non_finite_probabilities(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        binary_labels_from_probs(bad)


def test_binary_labels_rejects_two_dimensional_input() -> None:
    with pytest.raises(ValueError, match="1-D"):
        binary_labels_from_probs(np.array([[0.2, 0.8]], dtype=np.float32))


def test_accuracy_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        accuracy(np.array([0, 1]), np.array([0]))
