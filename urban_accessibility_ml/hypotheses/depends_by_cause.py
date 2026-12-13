"""Breakdown, decided after seeing the results, of the "depende del modelo" cases by the models below 80 %."""

from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.f1_loss import MODEL_NAMES
from urban_accessibility_ml.hypotheses.h4 import h4_below, h4_ratios
from urban_accessibility_ml.hypotheses.refutation import (
    HYPOTHESES,
    MODELS,
    STATES,
    models_below,
    verdicts,
)
from urban_accessibility_ml.modeling.evaluate import summarize_folds

LOGISTIC = "logistic_regression"
TREES = [m for m in MODELS if m != LOGISTIC]
CAUSES = ["solo regresión logística", "solo árboles", "regresión logística y árboles"]
ID = ["hipotesis", "particion", "perfil", "conjunto"]
MODEL_SETS = {"4 modelos": MODELS, "3 árboles": TREES} | {MODEL_NAMES[m]: [m] for m in MODELS}
SECONDARY = "secundario, decidido después de ver los resultados, solo con los 3 árboles"


def flags_by_case(tuned: pd.DataFrame) -> pd.DataFrame:
    """One row per case of H1, H2, H4 and H5 (tuned matrix, threshold 50 %), True per model below 80 %."""
    summary = summarize_folds(tuned, ["strategy", "feature_set", "profile", "model"])
    parts = [
        models_below(summary, feature_set)
        .reset_index()
        .rename(columns={"strategy": "particion", "profile": "perfil"})
        .assign(hipotesis=hypothesis, conjunto=feature_set)
        for hypothesis, feature_set in HYPOTHESES.items()
    ]
    h4 = h4_below(h4_ratios({"ajustada": tuned})).rename_axis(columns=None).reset_index()
    h4 = h4.rename(columns={"direccion": "particion"}).drop(columns="matriz")
    parts.append(h4.assign(hipotesis="H4", conjunto="completo"))
    return pd.concat(parts, ignore_index=True)[[*ID, *MODELS]]


def _cause(below: pd.DataFrame, state: pd.Series) -> pd.Series:
    """Cause of each "depende" case, empty for the others."""
    only_logistic = below[LOGISTIC] & ~below[TREES].any(axis=1)
    only_trees = ~below[LOGISTIC]
    cause = pd.Series(CAUSES[2], index=below.index)
    cause[only_trees] = CAUSES[1]
    cause[only_logistic] = CAUSES[0]
    return cause.where(state == STATES[1], "")


def breakdown_by_case(flags: pd.DataFrame) -> pd.DataFrame:
    """Per case: models below 80 %, main state, cause and secondary state (3 trees)."""
    below = flags[MODELS]
    table = flags[ID].copy()
    table["modelos_por_debajo"] = below.apply(lambda row: ";".join(row.index[row]), axis=1)
    table["estado"] = verdicts(below)
    table["causa"] = _cause(below, table["estado"])
    table["estado_arboles"] = verdicts(below[TREES])
    return table


def count_by_cause(cases: pd.DataFrame) -> pd.DataFrame:
    """Cases "depende del modelo" per hypothesis and cause (zero if none)."""
    counts = cases[cases["causa"] != ""].groupby(["hipotesis", "causa"]).size()
    index = pd.MultiIndex.from_product([sorted(cases["hipotesis"].unique()), CAUSES])
    counts = counts.reindex(index, fill_value=0).rename("casos")
    return counts.rename_axis(["hipotesis", "causa"]).reset_index()


def count_secondary(cases: pd.DataFrame) -> pd.DataFrame:
    """Cases per hypothesis in each state of the secondary verdict with only the 3 trees."""
    counts = cases.groupby(["hipotesis", "estado_arboles"]).size().unstack("estado_arboles")
    counts = counts.reindex(columns=STATES).fillna(0).astype(int).rename_axis(columns=None)
    return counts.reset_index().assign(analisis=SECONDARY)


def count_by_model(flags: pd.DataFrame) -> pd.DataFrame:
    """Per hypothesis and model: cases below 80 % and total cases."""
    grouped = flags.groupby("hipotesis")[MODELS]
    table = grouped.sum().stack().rename("casos_por_debajo").reset_index()
    table = table.rename(columns={"level_1": "modelo"})
    return table.assign(casos=table["hipotesis"].map(grouped.size()))


def _hypothesis_state(case_states: pd.Series) -> str:
    """Hypothesis state, as in the summary table: all its cases the same, or "depende"."""
    only = case_states.unique()
    return only[0] if len(only) == 1 else STATES[1]


def hypothesis_states(flags: pd.DataFrame) -> pd.DataFrame:
    """
    State of each hypothesis using only the models of each set.
    With one model, "depende" is about the cases and not the model, so it has no "del modelo".
    """
    rows = [
        {
            "hipotesis": hypothesis,
            "modelos": name,
            "estado": _hypothesis_state(verdicts(g[models])),
        }
        for hypothesis, g in flags.groupby("hipotesis")
        for name, models in MODEL_SETS.items()
    ]
    table = pd.DataFrame(rows)
    one_model = table["modelos"].map(lambda name: len(MODEL_SETS[name]) == 1)
    table.loc[one_model & (table["estado"] == STATES[1]), "estado"] = "depende"
    return table


def save_depends_by_cause(
    tuned: pd.DataFrame, folder: Path = REPORTS_DIR / "results"
) -> dict[str, pd.DataFrame]:
    """Compute the five tables and write them in reports/results/ (depende-*.csv)."""
    flags = flags_by_case(tuned)
    cases = breakdown_by_case(flags)
    tables = {
        "depende-por-causa": count_by_cause(cases),
        "depende-por-caso": cases,
        "depende-arboles-secundario": count_secondary(cases),
        "depende-por-modelo": count_by_model(flags),
        "depende-estado-hipotesis": hypothesis_states(flags),
    }
    for name, table in tables.items():
        table.to_csv(Path(folder) / f"{name}.csv", index=False)
    return tables
