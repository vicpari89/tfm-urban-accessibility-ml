import pandas as pd
import pytest

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.refutation import STATES, models_below, verdicts
from urban_accessibility_ml.modeling.evaluate import summarize_folds

# Cases "no refutada", "depende del modelo" and "refutada" at the threshold of 50 %, fixed in advance
EXPECTED = {
    ("tuned", "cartografico_aereo"): [3, 8, 1],
    ("tuned", "calle"): [8, 4, 0],
    ("tuned", "combinado"): [8, 4, 0],
    ("default", "cartografico_aereo"): [6, 6, 0],
    ("default", "calle"): [11, 1, 0],
    ("default", "combinado"): [11, 1, 0],
}


@pytest.mark.parametrize(("matrix", "feature_set"), EXPECTED)
def test_verdicts_of_the_saved_results_at_50_percent(matrix, feature_set):
    results = pd.read_csv(REPORTS_DIR / "results" / f"experiment-matrix-{matrix}.csv")
    summary = summarize_folds(results, ["strategy", "feature_set", "profile", "model"])
    counts = verdicts(models_below(summary, feature_set)).value_counts()
    assert counts.reindex(STATES, fill_value=0).tolist() == EXPECTED[(matrix, feature_set)]
