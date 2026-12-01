import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.explain.folds import MODEL
from urban_accessibility_ml.preprocessing.split import split_mixed

PROFILE = "funcional"
CODES = {"C": 0.0, "B": 0.5, "A": 1.0}


@pytest.fixture
def informative_df(city_df):
    """Only pendiente tells the class; the other 6 dimensions are constant."""
    df = city_df.copy()
    for d in DIMENSIONS:
        df[f"puntuacion_{d}_{PROFILE}"] = 0.3
    df[f"puntuacion_pendiente_{PROFILE}"] = df["clase_funcional"].map(CODES)
    return df


@pytest.fixture
def best_params(informative_df):
    """Tuned hyperparameters of the 5 folds of the mixed partition."""
    return {
        f"mixed/both/{s.fold}|{','.join(sorted(DIMENSIONS))}|{MODEL}": {"max_depth": 3}
        for s in split_mixed(informative_df)
    }
