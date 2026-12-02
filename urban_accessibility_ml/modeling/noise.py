"""Sensitivity to extraction errors (#11): noise added to the scores of the test.

Docs:
    - Noise: https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.normal.html
    - Clip:  https://numpy.org/doc/stable/reference/generated/numpy.clip.html
    - Seeds: https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng
"""

from itertools import product

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from urban_accessibility_ml.config import PROFILES, SEED
from urban_accessibility_ml.hypotheses.refutation import MODELS, STRATEGIES
from urban_accessibility_ml.modeling.evaluate import macro_f1
from urban_accessibility_ml.modeling.train import params_for, train_model
from urban_accessibility_ml.preprocessing.features import get_xy
from urban_accessibility_ml.preprocessing.split import ID_COL, Split, build_all_splits

LEVELS = [0.1, 0.25, 0.5]  # fractions of the std of each dimension in the train set
N_REPEATS = 10
NOISY_FEATURE_SETS = ["cartografico_aereo", "calle"]  # the ones obtained from images or maps
SCORE_MIN, SCORE_MAX = 0.0, 1.0  # the scores of the dataset are scaled to 0-1
CASE = ["estrategia", "conjunto", "perfil", "modelo", "nivel"]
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


def run_noise(
    df: pd.DataFrame,
    hyperparameters: dict,
    feature_sets: list[str] = NOISY_FEATURE_SETS,
    model_names: list[str] = MODELS,
    strategies: list[str] = STRATEGIES,
    profiles: list[str] = PROFILES,
    levels: list[float] = LEVELS,
    n_repeats: int = N_REPEATS,
) -> pd.DataFrame:
    """
    Run noise_by_fold on every fold of every combination.

    :param hyperparameters: {tuning_key: params} (best_params.json).
    :return: one row per fold, level and repetition, with conjunto, perfil and modelo first.
    :raises KeyError: if a fold has no tuned hyperparameters.
    """
    indexed = df.set_index(ID_COL, drop=False)
    splits = [(i, s) for i, s in enumerate(build_all_splits(indexed)) if s.strategy in strategies]
    parts = []
    for feature_set, profile, model_name in tqdm(
        list(product(feature_sets, profiles, model_names)), desc="noise"
    ):
        X, y = get_xy(indexed, feature_set, profile)
        for partition, split in splits:
            params = params_for(hyperparameters, split, feature_set, model_name)
            fold = noise_by_fold(X, y, split, partition, params, model_name, levels, n_repeats)
            parts.append(fold.assign(conjunto=feature_set, perfil=profile, modelo=model_name))
    table = pd.concat(parts, ignore_index=True)
    return table[["conjunto", "perfil", "modelo", *FOLD_COLUMNS]]


def summarize_noise(table: pd.DataFrame) -> pd.DataFrame:
    """
    Per case, model and level: F1 without noise, F1 with noise (mean and std of the repetitions)
    and the relative loss in %. The F1 of a case is the mean of its folds.
    """
    per_repeat = table.groupby([*CASE, "repeticion"])[["f1_sin_ruido", "f1_con_ruido"]].mean()
    summary = (
        per_repeat.reset_index()
        .groupby(CASE)
        .agg(
            f1_sin_ruido=("f1_sin_ruido", "mean"),
            f1_con_ruido_media=("f1_con_ruido", "mean"),
            f1_con_ruido_desv=("f1_con_ruido", "std"),
        )
    )
    summary["perdida_pct"] = (1 - summary["f1_con_ruido_media"] / summary["f1_sin_ruido"]) * 100
    return summary.reset_index()
