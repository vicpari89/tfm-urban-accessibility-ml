import matplotlib.pyplot as plt
import pandas as pd

from urban_accessibility_ml.config import DIMENSIONS
from urban_accessibility_ml.plotting.thesis_figures import (
    MODELS,
    SUBSETS,
    comma,
    dimensions_table,
    f1_percentage,
    h6_positions,
    h6_ranking_figure,
    noise_loss_figure,
    noise_loss_lines,
    threshold_labels,
)


def test_threshold_labels_mark_empty_and_repeated_sets():
    labels = threshold_labels("cartografico_aereo")
    assert labels[40] == "umbral del 40 %"
    assert labels[60] == "umbral del 60 % (= 50 %)"
    assert labels[75] == "umbral del 75 % (vacío)"


def test_comma_uses_the_decimal_comma():
    assert comma(0.8) == "0,80"
    assert comma(1.0, 1) == "1,0"


def test_dimensions_table_marks_empty_sets_and_writes_the_csv(tmp_path):
    table = dimensions_table(tmp_path)
    assert list(table.columns) == ["cartográfico y aéreo", "calle", "combinado"]
    assert table.loc[75, "cartográfico y aéreo"] == "(vacío)"
    assert table.loc[90, "calle"] == "anchura"
    assert (tmp_path / "dimensiones-por-umbral.csv").exists()


def test_f1_percentage_divides_the_mean_of_each_subset_by_the_one_of_completo():
    rows = [
        {"feature_set": fs, "model": m, "f1_macro": f1}
        for m in MODELS
        for fs, values in {"completo": [0.8, 1.0], "calle": [0.4, 0.5]}.items()
        for f1 in values
    ]
    for subset in set(SUBSETS) - {"calle"}:
        rows += [{"feature_set": subset, "model": m, "f1_macro": 0.72} for m in MODELS]
    table = f1_percentage(pd.DataFrame(rows))
    assert list(table.index) == SUBSETS and list(table.columns) == MODELS
    assert table.loc["calle"].tolist() == [50.0] * len(MODELS)


# Position of each dimension (pendiente, anchura, pavimento, cruces, senalizacion, iluminacion, mobiliario)
H6_POSITIONS = {
    "funcional": [6, 1, 2, 3, 5, 7, 4],
    "sensorial": [4, 1, 5, 3, 6, 7, 2],
    "cognitiva": [6, 1, 2, 5, 7, 4, 3],
}


def h6_ranking() -> pd.DataFrame:
    """The permutation as in H6_POSITIONS, Gini as 8 minus each position, and SHAP as the permutation."""
    rows = [
        [method, profile, dimension, 8 - position if method == "gini" else position]
        for method in ["permutacion", "gini", "shap"]
        for profile, positions in H6_POSITIONS.items()
        for dimension, position in zip(DIMENSIONS, positions)
    ]
    return pd.DataFrame(rows, columns=["metodo", "perfil", "dimension", "posicion"])


def test_h6_positions_has_a_row_per_dimension_and_a_column_per_profile():
    result = h6_positions(h6_ranking(), "permutacion")
    assert list(result.index) == DIMENSIONS
    assert list(result.columns) == ["funcional", "sensorial", "cognitiva"]
    assert result["funcional"].tolist() == [6, 1, 2, 3, 5, 7, 4]
    assert result["cognitiva"].tolist() == [6, 1, 2, 5, 7, 4, 3]


def test_h6_positions_takes_only_the_rows_of_the_method():
    result = h6_positions(h6_ranking(), "gini")
    assert result["sensorial"].tolist() == [4, 7, 3, 5, 2, 1, 6]  # 8 minus [4, 1, 5, 3, 6, 7, 2]


def test_h6_ranking_figure_has_a_panel_per_method_with_the_labels_in_spanish():
    fig = h6_ranking_figure(h6_ranking())
    first = fig.axes[0]
    assert [ax.get_title() for ax in fig.axes] == ["Permutación", "Gini", "SHAP"]
    assert [t.get_text() for t in first.get_yticklabels()][4:6] == ["señalización", "iluminación"]
    assert [t.get_text() for t in first.get_xticklabels()] == [
        "funcional",
        "sensorial",
        "cognitiva",
    ]
    assert fig._suptitle is None  # no title inside the figure
    plt.close(fig)


def test_h6_ranking_figure_writes_the_positions_and_marks_the_top_3_in_bold():
    fig = h6_ranking_figure(h6_ranking())
    cells = fig.axes[0].texts  # row by row: dimension x profile
    assert [t.get_text() for t in cells][:6] == ["6", "4", "6", "1", "1", "1"]
    assert sum(t.get_fontweight() == "bold" for t in cells) == 3 * 3  # 3 per profile
    plt.close(fig)


NOISE_LEVELS = [0.1, 0.25, 0.5]


def noise_loss() -> pd.DataFrame:
    """Mean loss of the model k (0 to 3 in MODELS order) at level 0.1, 0.25 and 0.5 is 10 + k, 25 + k, 50 + k."""
    rows = [
        [strategy, feature_set, model, level, level * 100 + k]
        for strategy in ["within_city", "mixed", "cross_city"]
        for feature_set in ["cartografico_aereo", "calle"]
        for k, model in enumerate(MODELS)
        for level in NOISE_LEVELS
    ]
    columns = ["estrategia", "conjunto", "modelo", "nivel", "perdida_media_pct"]
    return pd.DataFrame(rows, columns=columns)


def test_noise_loss_lines_has_a_row_per_level_and_a_column_per_model():
    result = noise_loss_lines(noise_loss(), "calle", "mixed")
    assert result.index.tolist() == NOISE_LEVELS
    assert list(result.columns) == MODELS
    assert result[MODELS[2]].tolist() == [12, 27, 52]  # model 2: 10 + 2, 25 + 2 and 50 + 2


def test_noise_loss_figure_has_a_panel_per_feature_set_and_strategy_with_the_labels_in_spanish():
    fig = noise_loss_figure(noise_loss())
    assert len(fig.axes) == 6  # 2 feature sets x 3 strategies
    top = [ax.get_title() for ax in fig.axes[:3]]
    assert top == ["dentro de la ciudad", "mezclada", "entre ciudades"]
    assert fig.axes[0].get_ylabel() == "cartográfico y aéreo\npérdida de F1 macro (%)"
    assert [t.get_text() for t in fig.axes[3].get_xticklabels()] == ["0,1", "0,25", "0,5"]
    assert fig._suptitle is None  # no title inside the figure
    plt.close(fig)


def test_noise_loss_figure_draws_a_line_per_model_with_its_values():
    fig = noise_loss_figure(noise_loss())
    lines = [line for line in fig.axes[0].lines if len(line.get_xdata()) == 3]
    assert [line.get_label() for line in lines] == [
        "regresión logística",
        "random forest",
        "XGBoost",
        "LightGBM",
    ]
    assert lines[1].get_ydata().tolist() == [11, 26, 51]  # model 1: 10 + 1, 25 + 1 and 50 + 1
    plt.close(fig)
