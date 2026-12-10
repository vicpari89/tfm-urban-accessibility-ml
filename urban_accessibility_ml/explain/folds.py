"""The tuned random forest of each fold of the mixed partition, for the importances of H6."""

from collections.abc import Iterator

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from urban_accessibility_ml.modeling.train import params_for, train_model
from urban_accessibility_ml.preprocessing.features import get_xy
from urban_accessibility_ml.preprocessing.split import ID_COL, Split, split_mixed

FEATURE_SET = "completo"
MODEL = "random_forest"


def fitted_folds(
    df: pd.DataFrame, profile: str, hyperparameters: dict
) -> Iterator[tuple[Split, RandomForestClassifier, pd.DataFrame, pd.Series]]:
    """
    Yield (split, trained model, X_test, y_test) for each fold of the mixed partition.

    :param df: unified dataset, with key_tramo as a column.
    :param hyperparameters: {tuning_key: params} (best_params.json).
    :raises KeyError: if a fold has no tuned hyperparameters.
    """
    indexed = df.set_index(ID_COL, drop=False)
    X, y = get_xy(indexed, FEATURE_SET, profile)
    for split in split_mixed(indexed):
        params = params_for(hyperparameters, split, FEATURE_SET, MODEL)
        model = train_model(MODEL, X.loc[split.train_ids], y.loc[split.train_ids], params)
        yield split, model, X.loc[split.test_ids], y.loc[split.test_ids]
