import pandas as pd
import pytest

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.f1_loss import MODEL_NAMES, f1_loss
from urban_accessibility_ml.hypotheses.refutation import MODELS
from urban_accessibility_ml.plotting.thesis_figures import f1_percentage

RESULTS = {
    "ajustada": pd.read_csv(REPORTS_DIR / "results" / "experiment-matrix-tuned.csv"),
    "por defecto": pd.read_csv(REPORTS_DIR / "results" / "experiment-matrix-default.csv"),
}
SETS = {
    "cartográfico y aéreo": ["cartografico_aereo"],
    "calle y combinado": ["calle", "combinado"],
}
LOSS = f1_loss(RESULTS)


@pytest.mark.parametrize("matrix", RESULTS)
def test_ratio_matches_f1_percentage_for_every_model_and_set(matrix):
    expected = f1_percentage(RESULTS[matrix]).round(1)
    table = LOSS[LOSS["matriz"] == matrix].set_index(["conjunto", "modelo"])["cociente_pct"]
    for set_name, subsets in SETS.items():
        for subset in subsets:
            for model in MODELS:
                assert table[(set_name, MODEL_NAMES[model])] == expected.loc[subset, model]


def test_loss_is_one_minus_the_ratio_and_every_set_has_12_cases():
    assert (LOSS["perdida_pct"] - (100 - LOSS["cociente_pct"])).abs().max() < 0.11
    assert LOSS["n_casos"].eq(12).all()
    assert len(LOSS) == len(MODELS) * len(SETS) * len(RESULTS)


def test_values_of_the_logistic_regression_with_the_cartographic_and_aerial_set():
    row = LOSS[
        (LOSS["modelo"] == "regresión logística")
        & (LOSS["conjunto"] == "cartográfico y aéreo")
        & (LOSS["matriz"] == "ajustada")
    ].iloc[0]
    assert (row["f1_conjunto"], row["f1_completo"]) == (0.704, 0.946)
    assert (row["cociente_pct"], row["perdida_pct"]) == (74.5, 25.5)
    assert row["perdida_max_4_modelos_pct"] == 25.5
    assert row["perdida_min_arboles_descriptivo_pct"] == 13.2  # random forest
