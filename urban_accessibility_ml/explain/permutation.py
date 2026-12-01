"""Permutation importance of the dimensions of one profile, on the test rows of each fold.

Setting of H6 (hypotheses/h6.py): tuned random forest, "completo" feature set, "mixed" partition.
"""

import pandas as pd
from sklearn.inspection import permutation_importance

from urban_accessibility_ml.config import DIMENSIONS, SEED
from urban_accessibility_ml.modeling.train import params_for, train_model
from urban_accessibility_ml.preprocessing.features import get_xy
from urban_accessibility_ml.preprocessing.split import ID_COL, split_mixed

FEATURE_SET = "completo"
MODEL = "random_forest"
SCORING = "f1_macro"
N_REPEATS = 10
COLUMNS = ["perfil", "fold", "dimension", "media", "desv"]


def permutation_by_fold(
    df: pd.DataFrame,
    profile: str,
    hyperparameters: dict,
    n_repeats: int = N_REPEATS,
) -> pd.DataFrame:
    """
    Permutation importance (drop in macro F1) of each dimension, on the test rows of each fold.

    :param df: unified dataset, with key_tramo as a column.
    :param profile: one of config.PROFILES.
    :param hyperparameters: {tuning_key: params} (best_params.json).
    :param n_repeats: permutations of each variable in each fold.
    :return: long table (perfil, fold, dimension, media, desv), 7 rows per fold. media and desv
        are the mean and standard deviation over the repeats.
    :raises KeyError: if a fold has no tuned hyperparameters.
    """
    indexed = df.set_index(ID_COL, drop=False)
    X, y = get_xy(indexed, FEATURE_SET, profile)
    rows = []
    for split in split_mixed(indexed):
        params = params_for(hyperparameters, split, FEATURE_SET, MODEL)
        model = train_model(MODEL, X.loc[split.train_ids], y.loc[split.train_ids], params)
        result = permutation_importance(
            model,
            X.loc[split.test_ids],
            y.loc[split.test_ids],
            scoring=SCORING,
            n_repeats=n_repeats,
            random_state=SEED,
        )
        rows += _importance_rows(result, profile, split.fold)
    return pd.DataFrame(rows, columns=COLUMNS)


def _importance_rows(result, profile: str, fold: int) -> list[list]:
    """One row per dimension (the columns of X follow config.DIMENSIONS)."""
    return [
        [profile, fold, dimension, mean, std]
        for dimension, mean, std in zip(
            DIMENSIONS, result.importances_mean, result.importances_std
        )
    ]
