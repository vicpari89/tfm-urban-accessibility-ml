import pandas as pd
import pytest

from urban_accessibility_ml.hypotheses.refutation import MODELS
from urban_accessibility_ml.hypotheses.h3 import (
    h3_by_model,
    h3_differences,
    h3_distribution,
    h3_states,
)


def _sensitivity(values: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One fold, threshold 40 and one case. values[model][feature_set] = macro F1."""
    rows = [
        {
            "threshold": 40,
            "feature_set": fs,
            "strategy": "mixed",
            "profile": "global",
            "model": m,
            "fold": 0,
            "f1_macro": f1,
            "balanced_accuracy": 0.0,
            "quadratic_weighted_kappa": 0.0,
        }
        for m, sets in values.items()
        for fs, f1 in sets.items()
    ]
    return pd.DataFrame(rows)


def _values(combined: float) -> dict[str, dict[str, float]]:
    return {
        m: {"cartografico_aereo": 0.6, "calle": 0.7, "combinado": combined}
        for m in [*MODELS, "dummy"]
    }


def test_h3_difference_is_the_combined_minus_the_best_of_the_other_two_and_skips_dummy():
    differences = h3_differences(_sensitivity(_values(0.75)), thresholds=[40])
    assert set(differences["model"]) == set(MODELS)
    assert differences["mejor_otros"].eq(0.7).all()
    assert differences["diferencia"].tolist() == pytest.approx([0.05] * len(MODELS))


@pytest.mark.parametrize(
    ("improving_models", "state"),
    [(4, "mejora"), (0, "no mejora"), (2, "depende del modelo")],
)
def test_h3_state_rule(improving_models, state):
    values = _values(0.7)  # difference 0 (not > 0) in all models
    for model in MODELS[:improving_models]:
        values[model]["combinado"] = 0.8
    states = h3_states(h3_differences(_sensitivity(values), thresholds=[40]))
    assert states["estado"].tolist() == [state]
    assert states["modelos_con_mejora"].tolist() == [improving_models]


def test_h3_tables_by_model_and_distribution():
    differences = h3_differences(_sensitivity(_values(0.8)), thresholds=[40])
    by_model = h3_by_model(differences)
    assert by_model["model"].tolist() == MODELS
    assert by_model["casos_con_mejora"].eq(1).all()
    distribution = h3_distribution(h3_states(differences))
    assert distribution.iloc[0].to_dict() == {
        "threshold": 40,
        "mejora": 1,
        "depende del modelo": 0,
        "no mejora": 0,
    }
