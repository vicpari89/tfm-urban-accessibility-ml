"""Stability of the top of H6 between the folds of the mixed partition. Descriptive, no verdict."""

from itertools import combinations
from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import REPORTS_DIR
from urban_accessibility_ml.hypotheses.h6 import (
    H6_PROFILES,
    METHOD_COLUMN,
    REFUTED_MIN_COMMON,
    importance_ranking,
    top_dimensions,
)


def fold_stability(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Per pair of folds of one profile: dimensions in common in the top of each fold."""
    tops = {
        fold: top_dimensions(importance_ranking(rows, column))
        for fold, rows in table.groupby("fold")
    }
    rows = []
    for a, b in combinations(tops, 2):
        common = [d for d in tops[a] if d in tops[b]]
        rows.append([a, b, len(common), ",".join(common)])
    return pd.DataFrame(rows, columns=["fold_a", "fold_b", "en_comun", "dimensiones_en_comun"])


def stability_by_method(importances: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The pairs of folds of every method and profile. importances is {method: long table}."""
    parts = [
        fold_stability(table[table["perfil"] == profile], METHOD_COLUMN[method]).assign(
            metodo=method, perfil=profile
        )
        for method, table in importances.items()
        for profile in H6_PROFILES
    ]
    pairs = pd.concat(parts, ignore_index=True)
    return pairs[["metodo", "perfil", "fold_a", "fold_b", "en_comun", "dimensiones_en_comun"]]


def stability_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per method and profile: fewest and most dimensions in common, and pairs with 2 or more."""
    summary = pairs.groupby(["metodo", "perfil"])["en_comun"].agg(
        minimo="min",
        maximo="max",
        parejas_con_2_o_mas=lambda c: (c >= REFUTED_MIN_COMMON).sum(),
    )
    return summary.reset_index()


def save_stability(
    importances: dict[str, pd.DataFrame], folder: Path = REPORTS_DIR / "results"
) -> dict[str, pd.DataFrame]:
    """Write the pairs of folds and their summary in reports/results/ (h6-estabilidad-*.csv)."""
    pairs = stability_by_method(importances)
    tables = {"h6-estabilidad-folds": pairs, "h6-estabilidad-resumen": stability_summary(pairs)}
    for name, table in tables.items():
        table.to_csv(Path(folder) / f"{name}.csv", index=False)
    return tables
