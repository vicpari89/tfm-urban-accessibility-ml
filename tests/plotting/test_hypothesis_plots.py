import pandas as pd

from urban_accessibility_ml.plotting.hypothesis_plots import threshold_label


def test_threshold_label_marks_empty_sets_and_repeated_ones():
    sets = pd.DataFrame(
        {
            "threshold": [40, 50, 60],
            "feature_set": ["cartografico_aereo"] * 3,
            "dimensions": [("anchura", "cruces"), ("cruces",), ("cruces",)],
        }
    )
    assert threshold_label(sets, "H1", 40) == "40 %"
    assert threshold_label(sets, "H1", 50) == "50 %"
    assert threshold_label(sets, "H1", 60) == "60 % (=50 %)"
    assert threshold_label(sets, "H1", 75) == "75 % (vacío)"
    assert threshold_label(sets, "H1", 60, "\n") == "60 %\n(=50 %)"
