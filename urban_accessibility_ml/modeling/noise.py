"""Sensitivity to extraction errors (#11): noise added to the scores of the test.

Docs:
    - Noise: https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html
"""

import numpy as np
import pandas as pd

SCORE_MIN, SCORE_MAX = 0.0, 1.0  # the scores of the dataset are scaled to 0-1


def perturb(
    X: pd.DataFrame, std: pd.Series, level: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Add gaussian noise of level x std to every score, clipped to the valid range."""
    noise = rng.normal(0.0, 1.0, X.shape) * (level * std.to_numpy())
    noisy = np.clip(X.to_numpy() + noise, SCORE_MIN, SCORE_MAX)
    return pd.DataFrame(noisy, index=X.index, columns=X.columns)
