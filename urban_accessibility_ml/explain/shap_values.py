"""SHAP importance (TreeSHAP) of the dimensions of one profile, on the test rows of each fold.

The importance of a dimension is the mean of |SHAP| over the test rows and the 3 classes.

Docs:
    - API:   https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
"""

import numpy as np
import pandas as pd
import shap

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.explain.folds import fitted_folds

COLUMNS = ["perfil", "fold", "dimension", "importancia"]


def shap_by_fold(df: pd.DataFrame, profile: str, hyperparameters: dict) -> pd.DataFrame:
    """
    Mean |SHAP| of each dimension, on the test rows of each fold.

    :return: long table (perfil, fold, dimension, importancia), 7 rows per fold.
    :raises KeyError: if a fold has no tuned hyperparameters.
    """
    rows = [
        [profile, split.fold, dimension, value]
        for split, model, X_test, _ in fitted_folds(df, profile, hyperparameters)
        for dimension, value in zip(
            DIMENSIONS, _mean_abs(shap.TreeExplainer(model).shap_values(X_test))
        )
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def _mean_abs(values) -> np.ndarray:
    """Mean |SHAP| per variable over rows and classes (values: list of classes or array rows x variables x classes)."""
    array = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    return np.abs(array).mean(axis=(0, 2))
