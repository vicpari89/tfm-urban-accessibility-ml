import pandas as pd

from urban_accessibility_ml.config import THRESHOLDS
from urban_accessibility_ml.hypotheses.refutation import (
    CASES,
    MODELS,
    models_below,
    models_below_grid,
    summaries_by_threshold,
    verdict_counts,
    verdicts,
)


def test_verdict_of_a_case_below_80_percent_in_two_models():
    summary = pd.DataFrame(
        [
            {
                "strategy": "mixed",
                "profile": "global",
                "feature_set": fs,
                "model": m,
                "f1_macro_mean": 1.0 if fs == "completo" else (0.5 if m in MODELS[:2] else 0.9),
            }
            for fs in ("completo", "calle")
            for m in MODELS
        ]
    )
    flags = models_below(summary, "calle")
    assert flags.iloc[0].tolist() == [True, True, False, False]
    assert verdicts(flags).tolist() == ["depende del modelo"]
    assert verdicts(flags.assign(**{m: False for m in MODELS})).tolist() == ["no refutada"]
    assert verdicts(flags.assign(**{m: True for m in MODELS})).tolist() == ["refutada"]


def _summary(sets: list[str]) -> pd.DataFrame:
    """One case (mixed, global): "completo" at 1.0 and the other sets at 0.5 in two models, 0.9 in the rest."""
    return pd.DataFrame(
        [
            {
                "strategy": "mixed",
                "profile": "global",
                "feature_set": fs,
                "model": m,
                "f1_macro_mean": 1.0 if fs == "completo" else (0.5 if m in MODELS[:2] else 0.9),
            }
            for fs in ["completo", *sets]
            for m in MODELS
        ]
    )


def test_counts_and_grid_by_threshold_with_an_empty_set():
    summaries = {40: _summary(["calle"]), 50: _summary([])}
    counts = verdict_counts(summaries, "H2")
    assert counts.loc[40].tolist() == [0, 1, 0]
    assert counts.loc[50].tolist() == [0, 0, 0]  # "calle" does not exist in 50: empty set
    grid = models_below_grid(summaries, "H2")
    assert grid.loc[40, ("mixed", "global")] == 2
    assert grid.loc[40].drop(("mixed", "global")).isna().all()
    assert grid.loc[50].isna().all()
    assert list(grid.columns) == CASES


def _folds(feature_set: str, f1: float, threshold: int | None = None) -> list[dict]:
    row = {
        "strategy": "mixed",
        "profile": "global",
        "feature_set": feature_set,
        "model": MODELS[0],
        "balanced_accuracy": 0.0,
        "quadratic_weighted_kappa": 0.0,
    }
    return [{**row, "fold": k, "f1_macro": f1, "threshold": threshold} for k in range(2)]


def test_summaries_by_threshold_take_completo_from_the_tuned_matrix():
    tuned = pd.DataFrame(_folds("completo", 1.0) + _folds("calle", 0.1))
    sensitivity = pd.DataFrame(_folds("calle", 0.9, 40) + _folds("calle", 0.4, 50))
    summaries = summaries_by_threshold(tuned, sensitivity)
    assert list(summaries) == THRESHOLDS
    by_set = summaries[40].set_index("feature_set")["f1_macro_mean"]
    assert by_set.to_dict() == {"completo": 1.0, "calle": 0.9}  # "calle" of the tuned one is ignored
    assert summaries[50].set_index("feature_set")["f1_macro_mean"]["calle"] == 0.4
    assert summaries[75]["feature_set"].tolist() == ["completo"]
