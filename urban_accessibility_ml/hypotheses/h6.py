"""Rule of H6, fixed before looking at any importance. The explanation goes in notebook 0.17."""

from itertools import combinations

import pandas as pd

from urban_accessibility_ml.config import DIMENSIONS, PROFILES

TOP_K = 3  # dimensions in the top of each profile
REFUTED_MIN_COMMON = 2  # refuted if the three pairs share this many or more
NOT_REFUTED_MAX_COMMON = 1  # not refuted if the three pairs share this many or fewer
H6_PROFILES = [p for p in PROFILES if p != "global"]
METHOD_COLUMN = {"permutacion": "media", "gini": "importancia"}  # method -> column of its table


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


def verdict(common_counts: pd.Series) -> str:
    """Verdict of H6 from the number of dimensions in common of the three pairs."""
    if (common_counts >= REFUTED_MIN_COMMON).all():
        return "refutada"
    if (common_counts <= NOT_REFUTED_MAX_COMMON).all():
        return "no refutada"
    return "depende"
