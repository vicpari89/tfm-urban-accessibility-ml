import numpy as np
import pandas as pd
import pytest

from urban_accessibility_ml.modeling.noise import perturb


class FixedRng:
    """Draws always the same standard normal value, to know the noise by hand."""

    def __init__(self, value: float):
        self.value = value

    def normal(self, loc, scale, size):
        return np.full(size, self.value)


def scores(*rows):
    return pd.DataFrame(rows, columns=["cruces", "mobiliario"], index=["a", "b"][: len(rows)])


STD = pd.Series([0.2, 0.1], index=["cruces", "mobiliario"])


def test_perturb_adds_level_times_std():
    # 0.5 + 1 * 0.5 * 0.2 = 0.6 and 0.2 + 1 * 0.5 * 0.1 = 0.25
    result = perturb(scores([0.5, 0.2]), STD, 0.5, FixedRng(1.0))
    assert result.iloc[0].tolist() == pytest.approx([0.6, 0.25])


def test_perturb_clips_to_the_range_of_the_scores():
    # 0.95 + 0.5 * 0.2 = 1.05 -> 1, and 0.05 - 0.5 * 0.2 = -0.05 -> 0
    assert perturb(scores([0.95, 0.95]), STD, 0.5, FixedRng(1.0)).iloc[0, 0] == 1.0
    assert perturb(scores([0.05, 0.05]), STD, 0.5, FixedRng(-1.0)).iloc[0, 0] == 0.0


def test_perturb_keeps_the_index_and_columns_and_level_zero_changes_nothing():
    X = scores([0.5, 0.2], [0.3, 0.9])
    pd.testing.assert_frame_equal(perturb(X, X.std(), 0.0, np.random.default_rng(0)), X)
