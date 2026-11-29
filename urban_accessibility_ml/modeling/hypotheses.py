"""Verdicts of H1, H2 and H5 from the experiment matrices (notebook 0.15 and thesis_figures)."""

import pandas as pd

from urban_accessibility_ml.config import MATRIX_MODELS
from urban_accessibility_ml.modeling.evaluate import cases_below

CASE = ["strategy", "profile"]
MODELS = [m for m in MATRIX_MODELS if m != "dummy"]
HYPOTHESES = {"H1": "cartografico_aereo", "H2": "calle", "H5": "combinado"}
STATES = ["no refutada", "depende del modelo", "refutada"]


def models_below(summary: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """True where the case (strategy, profile) is below 80 % of "completo", one column per model."""
    rows = summary[summary["feature_set"] == feature_set]
    index = rows.set_index(CASE).index.unique()
    out = pd.DataFrame(False, index=index, columns=MODELS)
    for model in MODELS:
        below = cases_below(summary, model)
        below = below[below["feature_set"] == feature_set]
        out.loc[list(zip(below["strategy"], below["profile"])), model] = True
    return out


def verdicts(flags: pd.DataFrame) -> pd.Series:
    """Verdict of each case: refuted in no model, in all of them, or depends on the model."""
    n = flags.sum(axis=1)
    return n.map(
        lambda k: STATES[0] if k == 0 else STATES[2] if k == len(flags.columns) else STATES[1]
    )
