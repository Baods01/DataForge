"""Binary-classification accuracy recomputed the way the official code does.

Upstream ``paper/lib/metrics.py::_get_labels_and_probs`` converts saved binary
probabilities to labels with ``labels = np.round(probs)``. NumPy uses
banker's rounding, so an exact ``0.5`` becomes ``0.0`` (class 0), not class 1.
For probabilities in [0, 1] this is equivalent to ``p > 0.5``; the
implementation below deliberately calls ``np.round`` so the tie behaves exactly
like the official code and stays testable at the boundary.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .constants import PROBABILITY_RULE


def binary_labels_from_probs(probs: np.ndarray) -> np.ndarray:
    """Convert positive-class probabilities to int64 labels via ``np.round``."""

    array = np.asarray(probs)
    if array.ndim != 1:
        raise ValueError(f"probabilities must be 1-D, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"probabilities must be floating point, got {array.dtype}")
    if not bool(np.isfinite(array).all()):
        raise ValueError("probabilities contain NaN or infinity")
    return np.round(array).astype(np.int64)


def accuracy(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Return accuracy after checking that both label vectors have equal length."""

    truth = np.asarray(labels_true)
    prediction = np.asarray(labels_pred)
    if truth.ndim != 1 or prediction.ndim != 1 or truth.shape != prediction.shape:
        raise ValueError(
            f"label vectors must be 1-D with the same length, got {truth.shape} "
            f"and {prediction.shape}"
        )
    if truth.size == 0:
        raise ValueError("cannot compute accuracy for an empty vector")
    return float(np.count_nonzero(truth == prediction) / truth.size)


def recompute_split(labels_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Recompute accuracy, tie information and class counts for one split."""

    truth = np.asarray(labels_true)
    probabilities = np.asarray(probs)
    predicted = binary_labels_from_probs(probabilities)
    if truth.shape != predicted.shape:
        raise ValueError(
            f"labels shape {truth.shape} does not match probabilities {predicted.shape}"
        )
    correct = int(np.count_nonzero(truth == predicted))
    ties = np.flatnonzero(probabilities == 0.5)
    return {
        "rule": PROBABILITY_RULE,
        "recomputed": float(correct / truth.size),
        "correct_count": correct,
        "class_zero_count": int(np.count_nonzero(truth == 0)),
        "class_one_count": int(np.count_nonzero(truth == 1)),
        "exact_half_ties": {
            "count": int(ties.size),
            "indices": [int(index) for index in ties],
            "labels": [int(truth[index]) for index in ties],
        },
    }
