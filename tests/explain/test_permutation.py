from types import SimpleNamespace

import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.explain.permutation import (
    COLUMNS,
    MODEL,
    _importance_rows,
    permutation_by_fold,
)
from urban_accessibility_ml.preprocessing.split import split_mixed

PROFILE = "funcional"
CODES = {"C": 0.0, "B": 0.5, "A": 1.0}


def test_importance_rows_follow_the_dimensions():
    result = SimpleNamespace(
        importances_mean=[0.2, 0, 0, 0, 0, 0, 0.1], importances_std=[0.05, 0, 0, 0, 0, 0, 0.01]
    )
    rows = _importance_rows(result, PROFILE, 3)
    assert rows[0] == [PROFILE, 3, "pendiente", 0.2, 0.05]
    assert rows[6] == [PROFILE, 3, "mobiliario", 0.1, 0.01]
    assert [r[2] for r in rows] == DIMENSIONS


@pytest.fixture
def informative_df(city_df):
    """Only pendiente tells the class; the other 6 dimensions are constant."""
    df = city_df.copy()
    for d in DIMENSIONS:
        df[f"puntuacion_{d}_{PROFILE}"] = 0.3
    df[f"puntuacion_pendiente_{PROFILE}"] = df["clase_funcional"].map(CODES)
    return df


def best_params_of_every_fold(df):
    return {
        f"mixed/both/{s.fold}|{','.join(sorted(DIMENSIONS))}|{MODEL}": {"max_depth": 3}
        for s in split_mixed(df)
    }


def test_only_the_informative_dimension_matters(informative_df):
    table = permutation_by_fold(
        informative_df, PROFILE, best_params_of_every_fold(informative_df), n_repeats=3
    )
    assert list(table.columns) == COLUMNS
    assert len(table) == 5 * len(DIMENSIONS)
    assert sorted(table["fold"].unique()) == [0, 1, 2, 3, 4]
    constant = table[table["dimension"] != "pendiente"]
    assert (constant["media"] == 0).all()
    assert (constant["desv"] == 0).all()
    assert (table[table["dimension"] == "pendiente"]["media"] > 0.3).all()


def test_fold_without_hyperparameters_raises(informative_df):
    with pytest.raises(KeyError):
        permutation_by_fold(informative_df, PROFILE, {}, n_repeats=1)
