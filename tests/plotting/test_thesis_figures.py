import pandas as pd

from urban_accessibility_ml.plotting.thesis_figures import (
    MODELS,
    SUBSETS,
    comma,
    dimensions_table,
    f1_percentage,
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
