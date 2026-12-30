"""Calculate accuracy and coverage together for a fixed confidence threshold."""

import numpy as np


def summarize(probabilities, labels, threshold):
    probs = np.asarray(probabilities)
    truth = np.asarray(labels)
    if probs.ndim != 2 or not probs.size or truth.shape != (len(probs),):
        raise ValueError("Pass one label per row of nonempty class probabilities")
    if not 0 <= threshold <= 1 or not np.isfinite(probs).all() or np.any(probs < 0):
        raise ValueError("Invalid threshold or probability")
    if (truth.dtype.kind not in "iu" or np.any(truth < 0)
            or np.any(truth >= probs.shape[1])):
        raise ValueError("Labels must be integer class indices within the probability columns")
    if np.any(probs > 1) or not np.allclose(probs.sum(axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Class probabilities must sum to one")
    accepted = probs.max(axis=1) >= threshold
    count = int(accepted.sum())
    accuracy = (
        float((probs[accepted].argmax(axis=1) == truth[accepted]).mean())
        if count
        else None
    )
    return {
        "threshold": float(threshold),
        "accepted_count": count,
        "coverage": count / len(truth),
        "accuracy": accuracy,
        "error_rate": None if accuracy is None else 1 - accuracy,
    }


def select_threshold(curve, target, min_count=10):
    """Prefer maximum coverage among development points meeting the target."""
    if not np.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("Target accuracy must be between zero and one")
    if isinstance(min_count, bool) or not isinstance(min_count, (int, np.integer)) or min_count < 1:
        raise ValueError("Minimum accepted count must be a positive integer")
    valid = [
        p
        for p in curve
        if p["accepted_count"] >= min_count
        and p["accuracy"] is not None
        and p["accuracy"] >= target
    ]
    return max(valid, key=lambda p: p["coverage"])["threshold"] if valid else None
