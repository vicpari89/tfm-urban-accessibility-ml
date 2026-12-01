"""Gini importance of the dimensions of one profile, in the trained model of each fold.

Docs:
    - API:        https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html (attribute feature_importances_)
    - User guide: https://scikit-learn.org/stable/modules/ensemble.html#random-forest-feature-importance
"""

import pandas as pd

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.explain.folds import fitted_folds

COLUMNS = ["perfil", "fold", "dimension", "importancia"]


def gini_by_fold(df: pd.DataFrame, profile: str, hyperparameters: dict) -> pd.DataFrame:
    """
    Gini importance (it adds up to 1 in each fold) of each dimension.

    :return: long table (perfil, fold, dimension, importancia), 7 rows per fold.
    :raises KeyError: if a fold has no tuned hyperparameters.
    """
    rows = [
        [profile, split.fold, dimension, value]
        for split, model, _, _ in fitted_folds(df, profile, hyperparameters)
        for dimension, value in zip(DIMENSIONS, model.feature_importances_)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
