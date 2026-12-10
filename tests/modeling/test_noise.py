import numpy as np
import pandas as pd
import pytest

from urban_accessibility_ml.modeling.noise import (
    FOLD_COLUMNS,
    noise_by_fold,
    noise_rng,
    perturb,
    run_noise,
    summarize_noise,
)
from urban_accessibility_ml.preprocessing.features import get_xy
from urban_accessibility_ml.preprocessing.split import build_all_splits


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


def test_noise_rng_is_fixed_per_partition_level_and_repetition():
    first = noise_rng(3, 1, 2).normal(size=3)
    assert first.tolist() == noise_rng(3, 1, 2).normal(size=3).tolist()
    assert first.tolist() != noise_rng(4, 1, 2).normal(size=3).tolist()
    assert first.tolist() != noise_rng(3, 1, 3).normal(size=3).tolist()


def mixed_fold(city_df):
    indexed = city_df.set_index("key_tramo", drop=False)
    X, y = get_xy(indexed, "cartografico_aereo", "funcional")
    splits = enumerate(build_all_splits(indexed))
    partition, split = next((i, s) for i, s in splits if s.strategy == "mixed")
    return X, y, split, partition


def test_noise_by_fold_has_a_row_per_level_and_repetition_and_no_change_at_level_zero(city_df):
    X, y, split, partition = mixed_fold(city_df)
    table = noise_by_fold(X, y, split, partition, None, "logistic_regression", [0.0, 0.5], 2)
    assert list(table.columns) == FOLD_COLUMNS
    assert table[["nivel", "repeticion"]].values.tolist() == [
        [0.0, 0],
        [0.0, 1],
        [0.5, 0],
        [0.5, 1],
    ]
    zero = table[table["nivel"] == 0.0]
    assert (zero["f1_con_ruido"] == zero["f1_sin_ruido"]).all()


def test_noise_by_fold_is_reproducible(city_df):
    X, y, split, partition = mixed_fold(city_df)
    first = noise_by_fold(X, y, split, partition, None, "logistic_regression", [0.5], 2)
    second = noise_by_fold(X, y, split, partition, None, "logistic_regression", [0.5], 2)
    pd.testing.assert_frame_equal(first, second)


def test_run_noise_runs_every_fold_of_the_strategy(city_df):
    table = run_noise(
        city_df,
        None,
        ["cartografico_aereo"],
        ["logistic_regression"],
        ["mixed"],
        ["funcional"],
        [0.5],
        2,
    )
    assert list(table.columns) == ["conjunto", "perfil", "modelo", *FOLD_COLUMNS]
    assert len(table) == 5 * 1 * 2  # 5 folds, 1 level, 2 repetitions
    assert set(table["estrategia"]) == {"mixed"}


def test_summarize_noise_by_hand():
    # Two folds. Without noise 0.8 and 0.6 (mean 0.7). With noise, repetition 0: 0.6 and 0.4
    # (mean 0.5), repetition 1: 0.4 and 0.2 (mean 0.3). Mean 0.4, std of 0.5 and 0.3 = 0.1414,
    # and the loss is (1 - 0.4 / 0.7) * 100 = 42.857 %.
    rows = [
        ["mixed", "both", 0, 0.5, 0, 0.8, 0.6], ["mixed", "both", 1, 0.5, 0, 0.6, 0.4],
        ["mixed", "both", 0, 0.5, 1, 0.8, 0.4], ["mixed", "both", 1, 0.5, 1, 0.6, 0.2],
    ]  # fmt: skip
    table = pd.DataFrame(rows, columns=FOLD_COLUMNS)
    table = table.assign(conjunto="calle", perfil="global", modelo="lightgbm")
    row = summarize_noise(table).iloc[0]
    assert row["f1_sin_ruido"] == pytest.approx(0.7)
    assert row["f1_con_ruido_media"] == pytest.approx(0.4)
    assert row["f1_con_ruido_desv"] == pytest.approx(0.1414, abs=1e-4)
    assert row["perdida_pct"] == pytest.approx(42.857, abs=1e-3)
