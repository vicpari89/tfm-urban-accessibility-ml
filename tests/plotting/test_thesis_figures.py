from urban_accessibility_ml.plotting.thesis_figures import comma, dimensions_table, threshold_labels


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
