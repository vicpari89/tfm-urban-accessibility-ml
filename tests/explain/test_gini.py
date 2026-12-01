import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.explain.gini import COLUMNS, gini_by_fold

PROFILE = "funcional"


def test_only_the_informative_dimension_has_gini(informative_df, best_params):
    table = gini_by_fold(informative_df, PROFILE, best_params)
    assert list(table.columns) == COLUMNS
    assert len(table) == 5 * len(DIMENSIONS)
    constant = table[table["dimension"] != "pendiente"]
    assert (constant["importancia"] == 0).all()
    assert table[table["dimension"] == "pendiente"]["importancia"].tolist() == pytest.approx([1] * 5)


def test_fold_without_hyperparameters_raises(informative_df):
    with pytest.raises(KeyError):
        gini_by_fold(informative_df, PROFILE, {})
