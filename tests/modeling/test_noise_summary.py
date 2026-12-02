import pandas as pd
import pytest

from urban_accessibility_ml.modeling.noise_summary import loss_by_level, save_noise_summary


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


def test_save_noise_summary_writes_the_csv(tmp_path):
    tables = save_noise_summary(noise_rows(), tmp_path)
    assert list(tables) == ["ruido-perdida"]
    saved = pd.read_csv(tmp_path / "ruido-perdida.csv")
    assert saved["perdida_media_pct"].tolist() == pytest.approx([4, 4])
