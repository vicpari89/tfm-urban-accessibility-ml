from urban_accessibility_ml.plotting.thesis_figures import comma, threshold_labels


def test_threshold_labels_mark_empty_and_repeated_sets():
    labels = threshold_labels("cartografico_aereo")
    assert labels[40] == "umbral del 40 %"
    assert labels[60] == "umbral del 60 % (= 50 %)"
    assert labels[75] == "umbral del 75 % (vacío)"


def test_comma_uses_the_decimal_comma():
    assert comma(0.8) == "0,80"
    assert comma(1.0, 1) == "1,0"
