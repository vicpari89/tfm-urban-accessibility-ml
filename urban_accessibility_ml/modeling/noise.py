"""Sensitivity to extraction errors (#11): noise added to the scores of the test.

Docs:
    - Noise: https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html
    - Clip:  https://numpy.org/doc/stable/reference/generated/numpy.clip.html
    - Seeds: https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng
"""

import numpy as np
import pandas as pd

from urban_accessibility_ml.config import SEED
from urban_accessibility_ml.modeling.evaluate import macro_f1
from urban_accessibility_ml.modeling.train import train_model
from urban_accessibility_ml.preprocessing.split import Split

LEVELS = [0.1, 0.25, 0.5]  # fractions of the std of each dimension in the train set
N_REPEATS = 10
SCORE_MIN, SCORE_MAX = 0.0, 1.0  # the scores of the dataset are scaled to 0-1
FOLD_COLUMNS = [
    "estrategia",
    "nombre",
    "pliegue",
    "nivel",
    "repeticion",
    "f1_sin_ruido",
    "f1_con_ruido",
]


def perturb(
    X: pd.DataFrame, std: pd.Series, level: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Add gaussian noise of level x std to every score, clipped to the valid range."""
    noise = rng.normal(0.0, 1.0, X.shape) * (level * std.to_numpy())
    noisy = np.clip(X.to_numpy() + noise, SCORE_MIN, SCORE_MAX)
    return pd.DataFrame(noisy, index=X.index, columns=X.columns)


def noise_rng(partition: int, level_index: int, repeat: int) -> np.random.Generator:
    """Generator with a fixed seed per partition, level and repetition, the same for every model."""
    return np.random.default_rng([SEED, partition, level_index, repeat])


def noise_by_fold(
    X: pd.DataFrame,
    y: pd.Series,
    split: Split,
    partition: int,
    params: dict | None,
    model_name: str,
    levels: list[float] = LEVELS,
    n_repeats: int = N_REPEATS,
) -> pd.DataFrame:
    """
    Train once on the train rows and measure the macro F1 of the test rows without and with noise.

    :param partition: position of the split in build_all_splits, to fix the seeds.
    :return: one row per level and repetition (FOLD_COLUMNS).
    """
    X_train, y_train = X.loc[split.train_ids], y.loc[split.train_ids]
    X_test, y_test = X.loc[split.test_ids], y.loc[split.test_ids]
    model = train_model(model_name, X_train, y_train, params)
    clean = macro_f1(y_test, model.predict(X_test))
    rows = [
        [split.strategy, split.name, split.fold, level, repeat, clean, f1]
        for level_index, level in enumerate(levels)
        for repeat, f1 in enumerate(
            _noisy_f1(
                model, X_test, y_test, X_train.std(), level, (partition, level_index), n_repeats
            )
        )
    ]
    return pd.DataFrame(rows, columns=FOLD_COLUMNS)


def _noisy_f1(
    model, X_test, y_test, std, level, seed: tuple[int, int], n_repeats: int
) -> list[float]:
    """Macro F1 of each repetition, predicting all of them in one call."""
    noisy = [perturb(X_test, std, level, noise_rng(*seed, r)) for r in range(n_repeats)]
    predictions = np.split(model.predict(pd.concat(noisy)), n_repeats)
    return [macro_f1(y_test, p) for p in predictions]
