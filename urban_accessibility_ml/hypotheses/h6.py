"""Rule of H6, fixed before looking at any importance. The explanation goes in notebook 0.17."""

from itertools import combinations
from math import comb
from pathlib import Path

import pandas as pd

from urban_accessibility_ml.config import DIMENSIONS, PROFILES, REPORTS_DIR
from urban_accessibility_ml.hypotheses.h6_expected import (
    expected_in_top,
    expected_weights,
    load_requirements,
)

TOP_K = 3  # dimensions in the top of each profile
REFUTED_MIN_COMMON = 2  # refuted if the three pairs share this many or more
NOT_REFUTED_MAX_COMMON = 1  # not refuted if the three pairs share this many or fewer
H6_PROFILES = [p for p in PROFILES if p != "global"]
METHOD_COLUMN = {
    "permutacion": "media",
    "gini": "importancia",
    "shap": "importancia",
}  # method -> column of its table


def importance_ranking(table: pd.DataFrame, column: str) -> pd.Series:
    """Mean importance of each dimension over the folds, from the largest. Ties keep the DIMENSIONS order."""
    mean = table.groupby("dimension")[column].mean().reindex(DIMENSIONS)
    return mean.sort_values(ascending=False, kind="stable")


def top_dimensions(ranking: pd.Series) -> list[str]:
    return list(ranking.index[:TOP_K])


def compare_profiles(rankings: dict[str, pd.Series]) -> pd.DataFrame:
    """Per pair of profiles: dimensions in common in the top and Spearman of the full rankings."""
    rows = []
    for a, b in combinations(rankings, 2):
        common = [d for d in top_dimensions(rankings[a]) if d in top_dimensions(rankings[b])]
        spearman = rankings[a].corr(rankings[b], method="spearman")
        rows.append([a, b, len(common), ",".join(common), spearman])
    columns = ["perfil_a", "perfil_b", "en_comun", "dimensiones_en_comun", "spearman"]
    return pd.DataFrame(rows, columns=columns)


def chance_of_sharing(
    min_common: int = REFUTED_MIN_COMMON, k: int = TOP_K, n_dimensions: int = len(DIMENSIONS)
) -> float:
    """Probability that two random tops of k dimensions among n share at least min_common (hypergeometric)."""
    favourable = sum(comb(k, j) * comb(n_dimensions - k, k - j) for j in range(min_common, k + 1))
    return favourable / comb(n_dimensions, k)


def verdict(common_counts: pd.Series) -> str:
    """Verdict of H6 from the number of dimensions in common of the three pairs."""
    if (common_counts >= REFUTED_MIN_COMMON).all():
        return "refutada"
    if (common_counts <= NOT_REFUTED_MAX_COMMON).all():
        return "no refutada"
    return "depende"


def save_h6(
    importances: dict[str, pd.DataFrame], folder: Path = REPORTS_DIR / "results"
) -> dict[str, pd.DataFrame]:
    """
    Compare the profiles with each method and write the tables in reports/results/ (h6-*.csv).

    :param importances: {method: long table of all the profiles}, methods of METHOD_COLUMN.
    """
    rankings = _rankings_by_method(importances)
    ranking = _rankings_table(rankings)
    comparison = _comparison_by_method(rankings)
    requirements = load_requirements()
    expected = expected_weights(requirements)
    tables = {
        "h6-ranking": ranking,
        "h6-comparacion-perfiles": comparison,
        "h6-veredicto": _verdict_by_method(comparison),
        "h6-importancia-esperada": expected,
        "h6-esperada": expected_by_method(ranking, expected),
        "h6-esperada-alguna": expected_by_method(
            ranking, expected_weights(requirements, "alguna")
        ),
    }
    _write_csv_files(tables, folder)
    return tables


def _rankings_by_method(importances: dict[str, pd.DataFrame]) -> dict[str, dict[str, pd.Series]]:
    return {
        method: {
            profile: importance_ranking(table[table["perfil"] == profile], METHOD_COLUMN[method])
            for profile in H6_PROFILES
        }
        for method, table in importances.items()
    }


def _comparison_by_method(rankings: dict[str, dict[str, pd.Series]]) -> pd.DataFrame:
    parts = [compare_profiles(r).assign(metodo=m) for m, r in rankings.items()]
    return pd.concat(parts, ignore_index=True)


def _verdict_by_method(comparison: pd.DataFrame) -> pd.DataFrame:
    counts = comparison.groupby("metodo")["en_comun"].agg(["min", "max", verdict])
    names = {"min": "minimo", "max": "maximo", "verdict": "veredicto"}
    return counts.rename(columns=names).reset_index()


def expected_by_method(ranking: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """
    Expected dimensions with HIGH weight that are in the top of each profile, per method.

    :param ranking: table like h6-ranking.csv (metodo, perfil, dimension, en_top).
    """
    parts = []
    for method, rows in ranking.groupby("metodo", sort=False):
        tops = {
            profile: list(r.loc[r["en_top"], "dimension"])
            for profile, r in rows.groupby("perfil", sort=False)
        }
        parts.append(expected_in_top(tops, expected).assign(metodo=method))
    return pd.concat(parts, ignore_index=True)


def _write_csv_files(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    for name, table in tables.items():
        table.to_csv(Path(folder) / f"{name}.csv", index=False)


def _rankings_table(rankings: dict[str, dict[str, pd.Series]]) -> pd.DataFrame:
    rows = [
        [m, p, d, value, position + 1, position < TOP_K]
        for m, by_profile in rankings.items()
        for p, ranking in by_profile.items()
        for position, (d, value) in enumerate(ranking.items())
    ]
    columns = ["metodo", "perfil", "dimension", "importancia", "posicion", "en_top"]
    return pd.DataFrame(rows, columns=columns)
