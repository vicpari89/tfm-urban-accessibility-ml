import numpy as np
import pytest

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.explain.shap_values import COLUMNS, _mean_abs, shap_by_fold

PROFILE = "funcional"
# 2 rows x 2 variables x 2 classes
VALUES = np.array([[[1, -1], [0, 0]], [[-3, 3], [0, 0]]])


def test_mean_abs_over_rows_and_classes():
    # first variable: (1 + 1 + 3 + 3) / 4 = 2. Second variable: 0.
    assert _mean_abs(VALUES).tolist() == [2, 0]


def test_mean_abs_accepts_a_list_with_one_array_per_class():
    per_class = [VALUES[:, :, 0], VALUES[:, :, 1]]
    assert _mean_abs(per_class).tolist() == [2, 0]


def test_only_the_informative_dimension_has_shap(informative_df, best_params):
    table = shap_by_fold(informative_df, PROFILE, best_params)
    assert list(table.columns) == COLUMNS
    assert len(table) == 5 * len(DIMENSIONS)
    constant = table[table["dimension"] != "pendiente"]
    assert (constant["importancia"] == 0).all()
    assert (table[table["dimension"] == "pendiente"]["importancia"] > 0).all()


def test_fold_without_hyperparameters_raises(informative_df):
    with pytest.raises(KeyError):
        shap_by_fold(informative_df, PROFILE, {})
