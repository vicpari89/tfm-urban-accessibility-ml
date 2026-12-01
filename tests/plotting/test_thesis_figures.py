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
