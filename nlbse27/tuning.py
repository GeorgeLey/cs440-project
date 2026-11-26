"""Class weights and threshold tuning. Thresholds are ONLY ever tuned on the validation split."""
import numpy as np

from .config import LABEL_NAMES


def compute_pos_weight(labels, mode="auto"):
    """neg/pos ratio per label; mode='sqrt' takes the square root, which is gentler."""
    labels = np.asarray(labels)
    pos = labels.sum(axis=0)
    w = (len(labels) - pos) / np.maximum(pos, 1)
    return (np.sqrt(w) if mode == "sqrt" else w).tolist()


def tune_thresholds(probs, labels, grid=np.round(np.arange(0.05, 0.96, 0.01), 2), verbose=True):
    """Threshold per label that maximises F1. Ties go to the threshold closest to 0.5."""
    labels, best = np.asarray(labels), []
    for i, name in enumerate(LABEL_NAMES):
        y, scores = labels[:, i], []
        for t in grid:
            p = probs[:, i] > t
            tp = (p & (y == 1)).sum()
            scores.append(2 * tp / max(p.sum() + y.sum(), 1))
        scores = np.array(scores)
        tied = np.flatnonzero(scores >= scores.max() - 1e-9)
        j = tied[np.argmin(abs(grid[tied] - 0.5))]
        if verbose:
            at_half = scores[np.argmin(abs(grid - 0.5))]
            print(f"{name}: threshold {grid[j]:.2f} -> F1 {scores[j]:.4f} (at 0.50: {at_half:.4f})")
        best.append(float(grid[j]))
    return tuple(best)
