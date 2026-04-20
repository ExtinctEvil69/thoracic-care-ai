"""Helpers for safe, user-facing probability display."""

from __future__ import annotations

import numpy as np


DISPLAY_EPSILON = 1e-3


def clip_unit_probability(prob: float, epsilon: float = DISPLAY_EPSILON) -> float:
    return float(np.clip(prob, epsilon, 1.0 - epsilon))


def normalize_probabilities_for_display(probs, epsilon: float = DISPLAY_EPSILON) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float32)
    arr = np.clip(arr, epsilon, None)
    total = float(arr.sum())
    if total <= 0:
        return np.full_like(arr, 1.0 / len(arr), dtype=np.float32)
    arr = arr / total
    return arr.astype(np.float32)


def display_percent(prob: float, digits: int = 1) -> float:
    return round(clip_unit_probability(prob) * 100, digits)
