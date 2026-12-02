import pandas as pd
import pytest

from urban_accessibility_ml.hypotheses.refutation import MODELS, STATES
from urban_accessibility_ml.modeling.noise_summary import (
    loss_by_level,
    noise_states,
    save_noise_summary,
    state_distribution,
)


def noise_rows() -> pd.DataFrame:
    """Two profiles of the same group with losses 10 and -2, and a profile of another group with 4."""
    rows = [
        ["mixed", "calle", "global", "lightgbm", 0.5, 10.0],
        ["mixed", "calle", "funcional", "lightgbm", 0.5, -2.0],
        ["mixed", "calle", "global", "random_forest", 0.5, 4.0],
    ]
    columns = ["estrategia", "conjunto", "perfil", "modelo", "nivel", "perdida_pct"]
    return pd.DataFrame(rows, columns=columns)


def test_loss_by_level_averages_the_profiles_of_each_group():
    # lightgbm: mean (10 + -2) / 2 = 4, min -2, max 10, 1 of 2 cases gains F1.
    result = loss_by_level(noise_rows()).set_index("modelo")
    row = result.loc["lightgbm"]
    assert (row["perdida_media_pct"], row["perdida_min_pct"], row["perdida_max_pct"]) == (
        4,
        -2,
        10,
    )
    assert (row["casos_con_ganancia"], row["casos"]) == (1, 2)
    assert result.loc[
        "random_forest", ["perdida_media_pct", "casos_con_ganancia", "casos"]
    ].tolist() == [4, 0, 1]


def test_loss_by_level_has_a_row_per_strategy_feature_set_model_and_level():
    assert len(loss_by_level(noise_rows())) == 2  # lightgbm and random_forest


def tuned_matrix() -> pd.DataFrame:
    """One fold of "completo" with macro F1 1.0 for every model."""
    rows = [["mixed", "both", 0, "completo", "global", m, 1.0, 1.0, 1.0] for m in MODELS]
    columns = ["strategy", "name", "fold", "feature_set", "profile", "model"]
    return pd.DataFrame(
        rows, columns=[*columns, "f1_macro", "balanced_accuracy", "quadratic_weighted_kappa"]
    )


def noise_of_one_case() -> pd.DataFrame:
    """
    Case mixed, global, "calle". Without noise every model has 0.9 (none is below 0.8 of 1.0). With
    level 0.25 the last model has 0.7 (1 below) and with level 0.5 all of them have 0.7 (4 below).
    """
    with_noise = {0.25: [0.9, 0.9, 0.9, 0.7], 0.5: [0.7, 0.7, 0.7, 0.7]}
    rows = [
        ["mixed", "calle", "global", model, level, 0.9, f1, (1 - f1 / 0.9) * 100]
        for level, f1s in with_noise.items()
        for model, f1 in zip(MODELS, f1s)
    ]
    columns = [
        "estrategia",
        "conjunto",
        "perfil",
        "modelo",
        "nivel",
        "f1_sin_ruido",
        "f1_con_ruido_media",
        "perdida_pct",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_noise_states_of_a_case_without_noise_and_with_each_level():
    result = noise_states(noise_of_one_case(), tuned_matrix())
    assert result[
        ["nivel", "modelos_por_debajo", "estado", "estado_sin_ruido", "cambia"]
    ].values.tolist() == [
        [0.0, 0, "no refutada", "no refutada", False],
        [0.25, 1, "depende del modelo", "no refutada", True],
        [0.5, 4, "refutada", "no refutada", True],
    ]


def test_noise_states_has_the_columns_of_the_case():
    result = noise_states(noise_of_one_case(), tuned_matrix())
    assert result[["conjunto", "estrategia", "perfil"]].drop_duplicates().values.tolist() == [
        ["calle", "mixed", "global"]
    ]


def test_state_distribution_counts_the_cases_of_each_state_and_the_ones_that_change():
    # Without noise 3 cases: 2 "no refutada" and 1 "depende", none changes. With level 0.5: 1 "depende"
    # and 2 "refutada" (no case is "no refutada", so that column is 0), and 2 of them changed.
    rows = [
        ["calle", 0.0, "no refutada", False], ["calle", 0.0, "no refutada", False],
        ["calle", 0.0, "depende del modelo", False],
        ["calle", 0.5, "depende del modelo", True], ["calle", 0.5, "refutada", True],
        ["calle", 0.5, "refutada", False],
    ]  # fmt: skip
    states = pd.DataFrame(rows, columns=["conjunto", "nivel", "estado", "cambia"])
    result = state_distribution(states)
    assert list(result.columns) == ["conjunto", "nivel", *STATES, "cambian"]
    assert result.values.tolist() == [
        ["calle", 0.0, 2, 1, 0, 0],
        ["calle", 0.5, 0, 1, 2, 2],
    ]


def test_save_noise_summary_writes_the_csv_files(tmp_path):
    tables = save_noise_summary(noise_of_one_case(), tuned_matrix(), tmp_path)
    assert list(tables) == ["ruido-perdida", "ruido-estado-por-caso", "ruido-reparto-casos"]
    assert len(pd.read_csv(tmp_path / "ruido-estado-por-caso.csv")) == 3
    assert len(pd.read_csv(tmp_path / "ruido-perdida.csv")) == 8  # 4 models x 2 levels
    assert (
        len(pd.read_csv(tmp_path / "ruido-reparto-casos.csv")) == 3
    )  # without noise and 2 levels
