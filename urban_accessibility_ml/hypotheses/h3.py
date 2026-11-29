"""Contrast of H3: does "combinado" improve on the best of the other two sets? (notebook 0.14)."""

from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.refutation import MODELS
from urban_accessibility_ml.modeling.evaluate import summarize_folds

# H3 can only be tested where combined has more dimensions than each of the other two sets
H3_THRESHOLDS = [40, 60]
H3_STATES = ["mejora", "depende del modelo", "no mejora"]
H3_SETS = ("cartografico_aereo", "calle")


def h3_differences(sensitivity: pd.DataFrame, thresholds: list[int] | None = None) -> pd.DataFrame:
    """
    Macro F1 of "combinado" minus the best of the other two sets, per threshold, strategy, profile
    and model (mean across folds). Columns "mejor_otros" and "diferencia".
    """
    thresholds = H3_THRESHOLDS if thresholds is None else thresholds
    data = sensitivity[
        sensitivity["threshold"].isin(thresholds) & sensitivity["model"].isin(MODELS)
    ]
    summary = summarize_folds(data, ["threshold", "feature_set", "strategy", "profile", "model"])
    wide = summary.pivot_table(
        index=["threshold", "strategy", "profile", "model"],
        columns="feature_set",
        values="f1_macro_mean",
    )
    missing = {"combinado", *H3_SETS} - set(wide.columns)
    if missing or wide.isna().any().any():
        raise ValueError("H3 needs the three sets in every threshold and case")
    wide = wide.rename(columns=lambda c: f"f1_{c}")
    wide["mejor_otros"] = wide[[f"f1_{s}" for s in H3_SETS]].max(axis=1)
    wide["diferencia"] = wide["f1_combinado"] - wide["mejor_otros"]
    return wide.reset_index()


def h3_states(differences: pd.DataFrame) -> pd.DataFrame:
    """
    State of each case: "mejora" if the difference is > 0 in every model, "no mejora" if it is
    <= 0 in every model, and "depende del modelo" otherwise (rule fixed in advance).
    """
    keys = ["threshold", "strategy", "profile"]
    improves = (
        (differences["diferencia"] > 0)
        .groupby([differences[k] for k in keys])
        .agg(["sum", "size"])
    )
    improves.columns = ["modelos_con_mejora", "modelos"]
    improves["estado"] = [
        H3_STATES[0] if n == total else H3_STATES[2] if n == 0 else H3_STATES[1]
        for n, total in zip(improves["modelos_con_mejora"], improves["modelos"])
    ]
    return improves.drop(columns="modelos").reset_index()


def h3_by_model(differences: pd.DataFrame) -> pd.DataFrame:
    """Per threshold and model: mean difference and number of cases (of 12) with difference > 0."""
    grouped = differences.assign(mejora=differences["diferencia"] > 0).groupby(
        ["threshold", "model"]
    )
    out = grouped.agg(
        diferencia_media=("diferencia", "mean"),
        casos_con_mejora=("mejora", "sum"),
        casos=("mejora", "size"),
    )
    out = out.reindex(MODELS, level="model").sort_index(level="threshold", sort_remaining=False)
    return out.reset_index()


def h3_distribution(states: pd.DataFrame) -> pd.DataFrame:
    """Per threshold: number of cases in each of the three states (zero if none)."""
    counts = states.groupby(["threshold", "estado"]).size().unstack("estado")
    return (
        counts.reindex(columns=H3_STATES)
        .fillna(0)
        .astype(int)
        .rename_axis(columns=None)
        .reset_index()
    )


def save_h3(
    sensitivity: pd.DataFrame, folder: Path = REPORTS_DIR / "results"
) -> dict[str, pd.DataFrame]:
    """Compute the four H3 tables (h3-*.csv) and write them in reports/results/."""
    differences = h3_differences(sensitivity)
    states = h3_states(differences)
    tables = {
        "h3-diferencias": differences,
        "h3-estado-por-caso": states,
        "h3-por-umbral-y-modelo": h3_by_model(differences),
        "h3-reparto-casos": h3_distribution(states),
    }
    for name, table in tables.items():
        table.to_csv(Path(folder) / f"{name}.csv", index=False)
    return tables
