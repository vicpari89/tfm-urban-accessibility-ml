"""Verdicts of H1, H2 and H5 from the experiment matrices (notebook 0.15 and thesis_figures)."""

import numpy as np
import pandas as pd

from urban_accessibility_ml.config import MATRIX_MODELS, PROFILES, THRESHOLDS
from urban_accessibility_ml.modeling.evaluate import cases_below, summarize_folds

CASE = ["strategy", "profile"]
MODELS = [m for m in MATRIX_MODELS if m != "dummy"]
HYPOTHESES = {"H1": "cartografico_aereo", "H2": "calle", "H5": "combinado"}
STATES = ["no refutada", "depende del modelo", "refutada"]
STRATEGIES = ["within_city", "mixed", "cross_city"]
CASES = [(s, p) for s in STRATEGIES for p in PROFILES]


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


def summaries_by_threshold(
    tuned: pd.DataFrame, sensitivity: pd.DataFrame
) -> dict[int, pd.DataFrame]:
    """summarize_folds per threshold; "completo" does not depend on it, so it comes from the tuned matrix."""
    keys = ["strategy", "feature_set", "profile", "model"]
    completo = summarize_folds(tuned[tuned["feature_set"] == "completo"], keys)
    return {
        t: pd.concat([completo, summarize_folds(sensitivity[sensitivity["threshold"] == t], keys)])
        for t in THRESHOLDS
    }


def verdict_counts(summaries: dict[int, pd.DataFrame], hypothesis: str) -> pd.DataFrame:
    """Cases in each state per threshold. A row that adds up to 0 is an empty set."""
    feature_set = HYPOTHESES[hypothesis]
    rows = {
        t: verdicts(models_below(summary, feature_set)).value_counts().reindex(STATES, fill_value=0)
        for t, summary in summaries.items()
    }
    return pd.DataFrame(rows).T.rename_axis("umbral")


def models_below_grid(summaries: dict[int, pd.DataFrame], hypothesis: str) -> pd.DataFrame:
    """Models below 80 % per threshold (rows) and case (columns). NaN if the set is empty."""
    feature_set = HYPOTHESES[hypothesis]
    grid = pd.DataFrame(np.nan, index=list(summaries), columns=pd.MultiIndex.from_tuples(CASES))
    for t, summary in summaries.items():
        if feature_set in summary["feature_set"].values:
            grid.loc[t] = models_below(summary, feature_set).sum(axis=1).reindex(CASES).to_numpy()
    return grid
